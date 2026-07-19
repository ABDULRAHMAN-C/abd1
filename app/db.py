import os
import json
import uuid
import pandas as pd
import numpy as np

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "db")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

class MockCollection:
    def __init__(self, db_name, collection_name):
        self.filepath = os.path.join(DB_DIR, db_name, f"{collection_name}.json")
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        self.collection_name = collection_name
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.docs = json.load(f)
            except Exception:
                self.docs = []
        else:
            self.docs = []
            self._save()

    def _save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.docs, f, indent=2, default=str)

    def _match(self, doc, query):
        if not query:
            return True
        for key, val in query.items():
            if key not in doc:
                return False
            doc_val = doc[key]
            
            # Allow query values to be dictionary (e.g. for simple $regex, $in, $gt, etc. if needed, or simple equality)
            if isinstance(val, dict):
                # Simple implementation of basic mongo operators if required
                # For this app, exact matching is mostly used
                pass
            
            # Handle case-insensitive exact string match
            elif isinstance(doc_val, str) and isinstance(val, str):
                if doc_val.strip().lower() != val.strip().lower():
                    return False
            # Handle standard match
            elif doc_val != val:
                return False
        return True

    def find(self, query=None):
        self._load()
        if not query:
            return self.docs
        return [doc for doc in self.docs if self._match(doc, query)]

    def find_one(self, query=None):
        self._load()
        for doc in self.docs:
            if self._match(doc, query):
                return doc
        return None

    def insert_one(self, document):
        self._load()
        doc = dict(document)
        if "_id" not in doc:
            doc["_id"] = str(uuid.uuid4())
        self.docs.append(doc)
        self._save()
        
        class InsertedResult:
            def __init__(self, inserted_id):
                self.inserted_id = inserted_id
        return InsertedResult(doc["_id"])

    def insert_many(self, documents):
        self._load()
        inserted_ids = []
        for document in documents:
            doc = dict(document)
            if "_id" not in doc:
                doc["_id"] = str(uuid.uuid4())
            self.docs.append(doc)
            inserted_ids.append(doc["_id"])
        self._save()
        return inserted_ids

    def update_one(self, query, update_doc):
        self._load()
        for doc in self.docs:
            if self._match(doc, query):
                if "$set" in update_doc:
                    for k, v in update_doc["$set"].items():
                        doc[k] = v
                else:
                    for k, v in update_doc.items():
                        doc[k] = v
                self._save()
                return True
        return False

    def count_documents(self, query=None):
        self._load()
        if not query:
            return len(self.docs)
        return sum(1 for doc in self.docs if self._match(doc, query))

    def delete_many(self, query=None):
        self._load()
        if not query:
            count = len(self.docs)
            self.docs = []
            self._save()
            return count
        before_count = len(self.docs)
        self.docs = [doc for doc in self.docs if not self._match(doc, query)]
        self._save()
        return before_count - len(self.docs)


class MockDatabase:
    def __init__(self, db_name):
        self.db_name = db_name
        self.collections = {}

    def __getitem__(self, collection_name):
        if collection_name not in self.collections:
            self.collections[collection_name] = MockCollection(self.db_name, collection_name)
        return self.collections[collection_name]


class MockMongoClient:
    def __init__(self, connection_uri=""):
        self.dbs = {}

    def __getitem__(self, db_name):
        if db_name not in self.dbs:
            self.dbs[db_name] = MockDatabase(db_name)
        return self.dbs[db_name]


# Establish DB connection
client = MockMongoClient()
db = client["agrivision_db"]

def get_db():
    return db

def seed_database():
    print("Seeding database...")

    # 1. Seed Rainfall
    rainfall_col = db["Rainfall"]
    if rainfall_col.count_documents() == 0:
        csv_path = os.path.join(DATA_DIR, "rainfall_data.csv")
        if os.path.exists(csv_path):
            try:
                # Read rainfall data, skipping meta rows
                df = pd.read_csv(csv_path, header=None)
                records = []
                for idx in range(6, len(df)):
                    row = df.iloc[idx]
                    district = str(row[1]).strip().upper()
                    if not district or district == "NAN" or district == "DISTRICT" or district == "TOTAL":
                        continue
                    
                    def clean_val(v):
                        try:
                            val_str = str(v).replace(",", "").strip()
                            return float(val_str) if val_str and val_str != "-" else 0.0
                        except Exception:
                            return 0.0

                    june_act = clean_val(row[2])
                    june_norm = clean_val(row[3])
                    july_act = clean_val(row[5])
                    july_norm = clean_val(row[6])
                    aug_act = clean_val(row[8])
                    aug_norm = clean_val(row[9])

                    records.append({
                        "district": district,
                        "june_actual": june_act,
                        "june_normal": june_norm,
                        "july_actual": july_act,
                        "july_normal": july_norm,
                        "aug_actual": aug_act,
                        "aug_normal": aug_norm,
                        "total_actual": round(june_act + july_act + aug_act, 2),
                        "total_normal": round(june_norm + july_norm + aug_norm, 2)
                    })
                if records:
                    rainfall_col.insert_many(records)
                    print(f"Rainfall collection seeded with {len(records)} records.")
            except Exception as e:
                print("Failed to seed Rainfall collection:", str(e))

    # 2. Seed LandUse
    land_use_col = db["LandUse"]
    if land_use_col.count_documents() == 0:
        csv_path = os.path.join(DATA_DIR, "land_use.csv")
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path, header=None)
                records = []
                for idx in range(7, len(df)):
                    row = df.iloc[idx]
                    district = str(row[1]).strip().upper()
                    if not district or district == "NAN" or district == "DISTRICT" or district == "TOTAL":
                        continue
                    
                    def clean_val(v):
                        try:
                            val_str = str(v).replace(",", "").replace(" ", "").strip()
                            return float(val_str) if val_str and val_str != "-" else 0.0
                        except Exception:
                            return 0.0

                    geo_area = clean_val(row[2])
                    forest = clean_val(row[3])
                    barren = clean_val(row[4])
                    non_agri = clean_val(row[5])
                    pastures = clean_val(row[6])
                    tree_crops = clean_val(row[7])
                    waste = clean_val(row[8])
                    other_fallow = clean_val(row[9])
                    curr_fallow = clean_val(row[10])
                    net_sown = clean_val(row[12])
                    total_cropped = clean_val(row[13])

                    records.append({
                        "district": district,
                        "geographical_area": geo_area,
                        "forest_area": forest,
                        "barren_land": barren,
                        "non_agricultural_use": non_agri,
                        "pastures": pastures,
                        "tree_crops": tree_crops,
                        "waste_land": waste,
                        "fallow_land": round(other_fallow + curr_fallow, 2),
                        "net_area_sown": net_sown,
                        "total_cropped_area": total_cropped,
                        "cropping_intensity_pct": round((total_cropped / net_sown * 100) if net_sown > 0 else 100, 2)
                    })
                if records:
                    land_use_col.insert_many(records)
                    print(f"LandUse collection seeded with {len(records)} records.")
            except Exception as e:
                print("Failed to seed LandUse collection:", str(e))

    # 3. Seed CropHistory
    crop_history_col = db["CropHistory"]
    if crop_history_col.count_documents() == 0:
        yield_path = os.path.join(DATA_DIR, "Tamilnadu agriculture yield data.csv")
        if os.path.exists(yield_path):
            try:
                df = pd.read_csv(yield_path)
                df = df.dropna(subset=["Crop", "Production"])
                records = []
                for _, row in df.iterrows():
                    def clean_num(val):
                        try:
                            if pd.isna(val):
                                return 0.0
                            return float(str(val).replace(",", "").strip())
                        except Exception:
                            return 0.0

                    area = clean_num(row["Area"])
                    prod = clean_num(row["Production"])
                    yield_val = round(prod / area, 4) if area > 0 else 0.0

                    records.append({
                        "state": str(row["State_Name"]).strip().upper(),
                        "district": str(row["District_Name"]).strip().upper(),
                        "year": int(row["Crop_Year"]),
                        "season": str(row["Season"]).strip().upper(),
                        "crop": str(row["Crop"]).strip().upper(),
                        "area": area,
                        "production": prod,
                        "yield": yield_val
                    })
                
                # Optionally seed Samba rice details from rice_production.csv
                rice_path = os.path.join(DATA_DIR, "rice_production.csv")
                if os.path.exists(rice_path):
                    rdf = pd.read_csv(rice_path, header=None)
                    for r_idx in range(7, len(rdf)):
                        r_row = rdf.iloc[r_idx]
                        r_dist = str(r_row[1]).strip().upper()
                        if not r_dist or r_dist == "NAN" or r_dist == "DISTRICT" or r_dist == "TOTAL":
                            continue

                        def clean_str_num(v):
                            try:
                                s = str(v).replace(",", "").replace(" ", "").strip()
                                return float(s) if s and s != "-" else 0.0
                            except Exception:
                                return 0.0

                        samba_area = clean_str_num(r_row[3])
                        samba_prod = clean_str_num(r_row[7])
                        samba_yield = clean_str_num(r_row[11]) / 1000.0  # kg/ha to tons/ha
                        
                        if samba_area > 0:
                            # Add some past years
                            for yr, multi in zip([2021, 2022, 2023, 2024], [0.88, 0.94, 0.97, 1.0]):
                                records.append({
                                    "state": "TAMIL NADU",
                                    "district": r_dist,
                                    "year": yr,
                                    "season": "SAMBA",
                                    "crop": "RICE",
                                    "area": round(samba_area, 2),
                                    "production": round(samba_prod * multi, 2),
                                    "yield": round(samba_yield * multi, 4)
                                })

                if records:
                    crop_history_col.insert_many(records)
                    print(f"CropHistory collection seeded with {len(records)} records.")
            except Exception as e:
                print("Failed to seed CropHistory collection:", str(e))

    # 4. Seed Soil Information
    soil_col = db["Soil"]
    if soil_col.count_documents() == 0:
        fao_path = os.path.join(DATA_DIR, "FAO_Crop_data.csv")
        records = []
        
        # We want to seed a robust default soil profile for all districts
        # First gather all unique Tamil Nadu districts from CropHistory
        tn_districts = []
        ch_docs = crop_history_col.find()
        if ch_docs:
            tn_districts = sorted(list(set(doc["district"] for doc in ch_docs)))
        else:
            # Fallback hardcoded list if history isn't loaded yet
            tn_districts = ["ARIYALUR", "COIMBATORE", "CUDDALORE", "DHARMAPURI", "DINDIGUL", "ERODE", 
                            "KANCHIPURAM", "KANNIYAKUMARI", "KARUR", "KRISHNAGIRI", "MADURAI", "NAGAPATTINAM", 
                            "NAMAKKAL", "PERAMBALUR", "PUDUKKOTTAI", "RAMANATHAPURAM", "SALEM", "SIVAGANGA", 
                            "THANJAVUR", "THENI", "THIRUVALLUR", "THIRUVANNAMALAI", "THIRUVARUR", "TUTICORIN", 
                            "TIRUCHIRAPPALLI", "TIRUNELVELI", "TIRUPPUR", "VELLORE", "VILLUPURAM", "VIRUDHUNAGAR"]

        # Parse FAO data if exists
        fao_data = {}
        if os.path.exists(fao_path):
            try:
                fdf = pd.read_csv(fao_path)
                tn_fdf = fdf[fdf["state"].str.lower() == "tamil nadu"].copy()
                if len(tn_fdf) > 0:
                    # Group by district to get baseline values
                    grouped = tn_fdf.groupby("district").agg({
                        "soil_N_kg_ha": "mean",
                        "soil_P_kg_ha": "mean",
                        "soil_K_kg_ha": "mean",
                        "soil_pH": "mean",
                        "rainfall_mm": "mean",
                        "temperature_C": "mean",
                        "humidity_pct": "mean"
                    }).reset_index()
                    for _, row in grouped.iterrows():
                        fao_data[row["district"].strip().upper()] = row
            except Exception as e:
                print("Failed to read FAO CSV during soil seeding:", str(e))

        # Generate soil profiles for each district
        for dist in tn_districts:
            # Deterministic hash to generate realistic varied values
            h = sum(ord(c) for c in dist)
            
            # Check if we have FAO mapping (using a regex/fuzzy match or default)
            fao_row = None
            for key, val in fao_data.items():
                if key in dist or dist in key:
                    fao_row = val
                    break
            
            if fao_row is not None:
                n = float(fao_row["soil_N_kg_ha"]) if not pd.isna(fao_row["soil_N_kg_ha"]) else 85.0
                p = float(fao_row["soil_P_kg_ha"]) if not pd.isna(fao_row["soil_P_kg_ha"]) else 38.0
                k = float(fao_row["soil_K_kg_ha"]) if not pd.isna(fao_row["soil_K_kg_ha"]) else 160.0
                ph = float(fao_row["soil_pH"]) if not pd.isna(fao_row["soil_pH"]) else 6.5
                rain = float(fao_row["rainfall_mm"]) if not pd.isna(fao_row["rainfall_mm"]) else 900.0
                temp = float(fao_row["temperature_C"]) if not pd.isna(fao_row["temperature_C"]) else 28.0
                hum = float(fao_row["humidity_pct"]) if not pd.isna(fao_row["humidity_pct"]) else 70.0
            else:
                # Generate deterministic soil variables
                n = 70.0 + (h % 50)
                p = 20.0 + (h % 30)
                k = 120.0 + (h % 140)
                ph = 5.8 + ((h % 20) * 0.1)
                temp = 25.0 + (h % 7)
                hum = 55.0 + (h % 30)
                rain = 600.0 + (h % 900)

            moisture = 20.0 + (rain * 0.02) + (h % 10)
            if moisture > 85.0: moisture = 85.0

            records.append({
                "state": "TAMIL NADU",
                "district": dist,
                "nitrogen": round(float(n), 2),
                "phosphorus": round(float(p), 2),
                "potassium": round(float(k), 2),
                "ph": round(float(ph), 2),
                "moisture": round(float(moisture), 2),
                "rainfall": round(float(rain), 2),
                "temperature": round(float(temp), 2),
                "humidity": round(float(hum), 2)
            })
            
        if records:
            soil_col.insert_many(records)
            print(f"Soil collection seeded with {len(records)} records.")

    # 5. Seed Fertilizer Recommendations
    fertilizer_col = db["Fertilizer"]
    if fertilizer_col.count_documents() == 0:
        fertilizers = [
            # Rice
            {
                "crop": "RICE",
                "soil_type": "Wet",
                "recommended_fertilizer": "Urea (Nitrogen)",
                "secondary_fertilizer": "DAP (Diammonium Phosphate)",
                "organic_fertilizer": "Farmyard Manure",
                "application_stage": "Vegetative Stage (tillering and panicle initiation)",
                "application_method": "Broadcasting in standing water",
                "nitrogen_level": "Medium",
                "phosphorus_level": "Low",
                "potassium_level": "High",
                "reason_en": "Nitrogen deficiency detected from soil characteristics. Rice in wet soils requires split doses of Urea to minimize leaching.",
                "reason_ta": "மண்ணின் தன்மையிலிருந்து நைட்ரஜன் குறைபாடு கண்டறியப்பட்டது. ஈரமான மண்ணில் உள்ள நெற்பயிரில் யூரியா கரைந்து வீணாவதை தடுக்க பிரித்து உரமிட வேண்டும்."
            },
            {
                "crop": "RICE",
                "soil_type": "Clay Soil",
                "recommended_fertilizer": "Urea + MOP",
                "secondary_fertilizer": "SSP (Single Super Phosphate)",
                "organic_fertilizer": "Green Manure (Daincha)",
                "application_stage": "Active Tillering Stage",
                "application_method": "Top dressing followed by weeding",
                "nitrogen_level": "Low",
                "phosphorus_level": "Medium",
                "potassium_level": "Low",
                "reason_en": "Clayey soil retains nutrients well, but nitrogen and potassium top-dressings boost panicle density.",
                "reason_ta": "களிமண் ஊட்டச்சத்துக்களை நன்றாக தக்கவைத்துக் கொள்கிறது, ஆனால் நைட்ரஜன் மற்றும் பொட்டாசியம் மேல்-உரமிடுதல் கதிர் அடர்த்தியை அதிகரிக்கும்."
            },
            # Groundnut
            {
                "crop": "GROUNDNUT",
                "soil_type": "Dry",
                "recommended_fertilizer": "Single Super Phosphate (SSP)",
                "secondary_fertilizer": "Gypsum",
                "organic_fertilizer": "Compost",
                "application_stage": "Before Sowing (Basal)",
                "application_method": "Soil incorporation during land preparation",
                "nitrogen_level": "Medium",
                "phosphorus_level": "Low",
                "potassium_level": "Medium",
                "reason_en": "Dry soil with phosphorus deficiency. Groundnut requires SSP for sulfur and phosphorus, and Gypsum for pod development.",
                "reason_ta": "பாஸ்பரஸ் குறைபாடு கொண்ட வறண்ட மண். நிலக்கடலைக்கு கந்தகம் மற்றும் பாஸ்பரஸிற்காக SSP-யும், காய் வளர்ச்சிக்கு ஜிப்சமும் தேவைப்படுகிறது."
            },
            {
                "crop": "GROUNDNUT",
                "soil_type": "Sandy Soil",
                "recommended_fertilizer": "Gypsum + Borax",
                "secondary_fertilizer": "MOP (Muriate of Potash)",
                "organic_fertilizer": "Vermicompost",
                "application_stage": "Pegging Stage (40-45 days after sowing)",
                "application_method": "Side dressing near root zone",
                "nitrogen_level": "Low",
                "phosphorus_level": "Low",
                "potassium_level": "Low",
                "reason_en": "Sandy soils leach nutrients quickly; gypsum supplies calcium and boron prevents hollow heart in groundnut pods.",
                "reason_ta": "மணல் மண் ஊட்டச்சத்துக்களை விரைவாக வெளியேற்றுகிறது; ஜிப்சம் கால்சியத்தை வழங்குகிறது மற்றும் போராக்ஸ் நிலக்கடலையில் வெற்றுக்காய்கள் உருவாவதை தடுக்கிறது."
            },
            # Turmeric
            {
                "crop": "TURMERIC",
                "soil_type": "Loamy Soil",
                "recommended_fertilizer": "Urea + MOP Complex",
                "secondary_fertilizer": "Micronutrient Mixture",
                "organic_fertilizer": "Neem Cake",
                "application_stage": "Earthing-up Stage (60 and 120 days after planting)",
                "application_method": "Ring placement around plants",
                "nitrogen_level": "Medium",
                "phosphorus_level": "Medium",
                "potassium_level": "Low",
                "reason_en": "Turmeric is a heavy feeder of potassium; loamy soils with neem cake prevent rhizome rot and feed active roots.",
                "reason_ta": "மஞ்சள் பயிருக்கு அதிக பொட்டாசியம் தேவை; வேப்பம் புண்ணாக்கு கலந்த வண்டல் மண் வேர் அழுகலைத் தடுத்து வேர்களுக்குச் சத்துக்களை வழங்குகிறது."
            },
            # Maize
            {
                "crop": "MAIZE",
                "soil_type": "Alluvial Soil",
                "recommended_fertilizer": "NPK 17-17-17 Complex",
                "secondary_fertilizer": "Zinc Sulfate",
                "organic_fertilizer": "Compost",
                "application_stage": "Knee-high Stage (30-35 days)",
                "application_method": "Band placement along rows",
                "nitrogen_level": "Low",
                "phosphorus_level": "Medium",
                "potassium_level": "Medium",
                "reason_en": "Maize grows rapidly and requires balanced NPK. Zinc application prevents leaf chlorosis (white bud disease).",
                "reason_ta": "சோளம் வேகமாக வளரும் பயிர் என்பதால் சமச்சீர் NPK தேவைப்படுகிறது. துத்தநாகம் இடுவது இலை வெளுப்படைவதை (வெள்ளை மொட்டு நோய்) தடுக்கிறது."
            },
            # Sugarcane
            {
                "crop": "SUGARCANE",
                "soil_type": "Black Soil",
                "recommended_fertilizer": "Ammonium Sulfate",
                "secondary_fertilizer": "MOP",
                "organic_fertilizer": "Pressmud",
                "application_stage": "Tillering Phase (90 days after planting)",
                "application_method": "Deep soil placement along trenches",
                "nitrogen_level": "Low",
                "phosphorus_level": "High",
                "potassium_level": "Medium",
                "reason_en": "Sugarcane requires substantial nitrogen for vegetative growth and cane height, and potassium to increase sugar content.",
                "reason_ta": "கரும்பு வளர்ச்சி மற்றும் உயரத்திற்கு கணிசமான நைட்ரஜனும், சர்க்கரை அளவை அதிகரிக்க பொட்டாசியமும் தேவைப்படுகிறது."
            },
            # Cotton
            {
                "crop": "COTTON",
                "soil_type": "Black Soil",
                "recommended_fertilizer": "Urea + SSP Complex",
                "secondary_fertilizer": "Magnesium Sulfate",
                "organic_fertilizer": "Farmyard Manure",
                "application_stage": "Square Formation Stage",
                "application_method": "Top dressing and earthing up",
                "nitrogen_level": "Medium",
                "phosphorus_level": "Low",
                "potassium_level": "High",
                "reason_en": "Cotton in heavy black soil requires phosphorus for root anchorage and magnesium to prevent leaf reddening.",
                "reason_ta": "பருத்தி பயிருக்கு வேர் பிடிக்க பாஸ்பரஸும், இலை சிவப்பாவதைத் தடுக்க மெக்னீசியம் சல்பேட்டும் தேவைப்படுகிறது."
            },
            # General default
            {
                "crop": "DEFAULT",
                "soil_type": "General",
                "recommended_fertilizer": "NPK 15-15-15 Complex",
                "secondary_fertilizer": "Micronutrients",
                "organic_fertilizer": "Farmyard Manure",
                "application_stage": "Vegetative Stage",
                "application_method": "Soil incorporation near roots",
                "nitrogen_level": "Medium",
                "phosphorus_level": "Medium",
                "potassium_level": "Medium",
                "reason_en": "A balanced NPK fertilizer is recommended to maintain overall soil nutrient balance for healthy crop growth.",
                "reason_ta": "பயிரின் ஆரோக்கியமான வளர்ச்சிக்கு மண்ணின் ஒட்டுமொத்த ஊட்டச்சத்து சமநிலையை பராமரிக்க சமச்சீர் NPK உரம் பரிந்துரைக்கப்படுகிறது."
            }
        ]
        fertilizer_col.insert_many(fertilizers)
        print("Fertilizer collection seeded.")

    # 6. Ensure Predictions collection is initialized (creates empty JSON file)
    predictions_col = db["Predictions"]
    if predictions_col.count_documents() == -1: # Just to trigger init
        pass

    print("Database seeding completed.")

if __name__ == "__main__":
    seed_database()
