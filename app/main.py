import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, List, Optional

# Set path to import app modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from db import get_db, seed_database
from ml import predict_crop_and_yield, CLASSIFIER_PATH, train_models

app = FastAPI(title="AgriVision AI Tamil Nadu")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Seed database on startup
@app.on_event("startup")
def startup_event():
    seed_database()
    # Check if models are trained, if not train them on startup
    if not os.path.exists(CLASSIFIER_PATH):
        print("Models not pre-trained. Running training pipeline on startup...")
        try:
            train_models()
        except Exception as e:
            print("Failed to train models on startup:", str(e))

class CropPredictionRequest(BaseModel):
    district: str
    season: str
    area: float

class FertilizerRecommendationRequest(BaseModel):
    crop: str
    soil_type: str
    nitrogen: Optional[float] = None
    phosphorus: Optional[float] = None
    potassium: Optional[float] = None
    ph: Optional[float] = None
    moisture: Optional[float] = None

# Crop economic mapping (Per Ton price, Per Hectare cost)
CROP_ECONOMICS = {
    "RICE": {"price": 28000.0, "cost": 45000.0},
    "GROUNDNUT": {"price": 75000.0, "cost": 55000.0},
    "TURMERIC": {"price": 110000.0, "cost": 90000.0},
    "MAIZE": {"price": 22000.0, "cost": 35000.0},
    "SUGARCANE": {"price": 3200.0, "cost": 80000.0},
    "COTTON": {"price": 65000.0, "cost": 45000.0},
    "COTTON(LINT)": {"price": 65000.0, "cost": 45000.0},
    "BANANA": {"price": 25000.0, "cost": 95000.0},
    "COCONUT": {"price": 30000.0, "cost": 40000.0},
    "MILLETS": {"price": 25000.0, "cost": 20000.0},
    "PULSES": {"price": 60000.0, "cost": 22000.0},
    "DEFAULT": {"price": 30000.0, "cost": 30000.0}
}

@app.post("/api/predict-crop")
def predict_crop(req: CropPredictionRequest):
    db = get_db()
    
    district = req.district.strip().upper()
    season = req.season.strip().upper()
    area = req.area
    
    if area <= 0:
        raise HTTPException(status_code=400, detail="Area must be greater than zero.")

    # 1. Run predictions
    try:
        pred_res = predict_crop_and_yield(district, season, area)
    except Exception as e:
        # Fallback to training and retrying once
        try:
            train_models()
            pred_res = predict_crop_and_yield(district, season, area)
        except Exception as err:
            raise HTTPException(status_code=500, detail=f"Prediction error: {str(err)}")

    crop = pred_res["predicted_crop"]
    yield_val = pred_res["expected_yield"]
    confidence = pred_res["confidence_score"]
    model_name = pred_res["model_name"]
    accuracy = pred_res["accuracy"]
    env = pred_res["environmental_params"]

    # 2. Economic estimations
    eco = CROP_ECONOMICS.get(crop, CROP_ECONOMICS["DEFAULT"])
    expected_production = yield_val * area
    revenue = expected_production * eco["price"]
    total_cost = area * eco["cost"]
    profit = revenue - total_cost

    # 3. Load historical data of this crop in this district for comparison charts
    crop_history = db["CropHistory"].find({"district": district, "crop": crop})
    
    # Organize by year
    yearly_data = {}
    for record in crop_history:
        year = record["year"]
        yearly_data[year] = {
            "yield": record.get("yield", 0.0),
            "production": record.get("production", 0.0)
        }
        
    sorted_years = sorted(list(yearly_data.keys()))[-10:]  # Limit to last 10 years
    chart_labels = [str(y) for y in sorted_years]
    chart_yields = [round(yearly_data[y]["yield"], 2) for y in sorted_years]
    chart_productions = [round(yearly_data[y]["production"], 2) for y in sorted_years]
    
    # Append current predicted 2026 data
    chart_labels.append("2026 (Pred)")
    chart_yields.append(round(yield_val, 2))
    chart_productions.append(round(expected_production, 2))

    # 4. English & Tamil justification generation
    # Formatting reasons with actual parameters
    reason_en = (f"Recommended {crop.capitalize()} because of favorable weather (Rainfall: {env['rainfall']}mm, Temp: {env['temperature']}°C) "
                 f"and suitable pH ({env['ph']}) in {district.capitalize()} during {season.capitalize()} season. "
                 f"Historical yields indicate high productivity of {yield_val} Tons/Hectare.")
                 
    reason_ta = (f"{district.capitalize()} மாவட்டத்தில் {season.capitalize()} பருவத்தில் சாதகமான வானிலை (மழைப்பொழிவு: {env['rainfall']} மி.மீ, "
                 f"வெப்பநிலை: {env['temperature']}°C) மற்றும் பொருத்தமான pH ({env['ph']}) காரணமாக {crop.capitalize()} பயிர் பரிந்துரைக்கப்படுகிறது. "
                 f"முந்தைய வரலாற்று மகசூல் தரவுகள் ஹெக்டேருக்கு {yield_val} டன் உற்பத்தியை காட்டுகின்றன.")

    # 5. Save the prediction result in database
    pred_doc = {
        "district": district,
        "season": season,
        "area": area,
        "predicted_crop": crop,
        "expected_yield": round(yield_val, 2),
        "expected_production": round(expected_production, 2),
        "estimated_profit": round(profit, 2),
        "confidence_score": round(confidence, 2),
        "model_used": model_name,
        "model_accuracy": accuracy,
        "rainfall_mm": env["rainfall"],
        "soil_N": env["nitrogen"],
        "soil_P": env["phosphorus"],
        "soil_K": env["potassium"],
        "soil_pH": env["ph"]
    }
    db["Predictions"].insert_one(pred_doc)

    return {
        "recommended_crop": crop,
        "expected_yield": round(yield_val, 2),
        "expected_production": round(expected_production, 2),
        "estimated_profit": round(profit, 2),
        "confidence_score": round(confidence, 2),
        "model_name": model_name,
        "model_accuracy": round(accuracy * 100, 2),
        "environmental_params": env,
        "reason_en": reason_en,
        "reason_ta": reason_ta,
        "chart_data": {
            "labels": chart_labels,
            "yields": chart_yields,
            "productions": chart_productions
        },
        "alternatives": pred_res.get("alternatives", [])
    }

@app.post("/api/recommend-fertilizer")
def recommend_fertilizer(req: FertilizerRecommendationRequest):
    db = get_db()
    
    crop = req.crop.strip().upper()
    soil_type = req.soil_type.strip()
    
    # 1. Fetch soil defaults based on soil type
    # We will generate deterministic profiles based on soil type if parameters are not provided
    soil_defaults = {
        "Wet": {"moisture": 70.0, "ph": 6.8, "n": 95.0, "p": 22.0, "k": 180.0},
        "Dry": {"moisture": 15.0, "ph": 6.2, "n": 45.0, "p": 12.0, "k": 110.0},
        "Sandy Soil": {"moisture": 12.0, "ph": 6.0, "n": 35.0, "p": 15.0, "k": 90.0},
        "Clay Soil": {"moisture": 55.0, "ph": 7.2, "n": 110.0, "p": 45.0, "k": 220.0},
        "Loamy Soil": {"moisture": 40.0, "ph": 6.5, "n": 85.0, "p": 38.0, "k": 160.0},
        "Black Soil": {"moisture": 35.0, "ph": 7.5, "n": 90.0, "p": 30.0, "k": 240.0},
        "Red Soil": {"moisture": 25.0, "ph": 5.8, "n": 70.0, "p": 20.0, "k": 140.0},
        "Alluvial Soil": {"moisture": 45.0, "ph": 7.0, "n": 100.0, "p": 40.0, "k": 200.0}
    }
    
    defaults = soil_defaults.get(soil_type, soil_defaults["Loamy Soil"])
    
    n = req.nitrogen if req.nitrogen is not None else defaults["n"]
    p = req.phosphorus if req.phosphorus is not None else defaults["p"]
    k = req.potassium if req.potassium is not None else defaults["k"]
    ph = req.ph if req.ph is not None else defaults["ph"]
    moisture = req.moisture if req.moisture is not None else defaults["moisture"]

    # 2. Look up seeded Fertilizer recommendations in DB
    # Try exact match on crop and soil type first
    rec = db["Fertilizer"].find_one({"crop": crop, "soil_type": soil_type})
    if not rec:
        # Match crop with general/any soil type
        rec = db["Fertilizer"].find_one({"crop": crop})
    if not rec:
        # Fallback to default recommendations
        rec = db["Fertilizer"].find_one({"crop": "DEFAULT"})

    # Make dynamic adjustments based on N-P-K thresholds
    n_status = "Medium"
    if n < 50:
        n_status = "Low"
    elif n > 110:
        n_status = "High"

    p_status = "Medium"
    if p < 20:
        p_status = "Low"
    elif p > 45:
        p_status = "High"

    k_status = "Medium"
    if k < 120:
        k_status = "Low"
    elif k > 220:
        k_status = "High"

    # Fertility rating calculation
    score = 100
    if n_status == "Low": score -= 20
    if p_status == "Low": score -= 20
    if k_status == "Low": score -= 20
    if ph < 5.5 or ph > 8.0: score -= 20
    if moisture < 15.0 or moisture > 85.0: score -= 20
    
    soil_health = "Good"
    if score < 50:
        soil_health = "Poor"
    elif score < 75:
        soil_health = "Fair"

    # Assemble dynamic recommendations if custom NPK triggers deficiencies
    rec_fert = rec["recommended_fertilizer"]
    sec_fert = rec["secondary_fertilizer"]
    org_fert = rec["organic_fertilizer"]
    stage = rec["application_stage"]
    method = rec["application_method"]
    reason_en = rec["reason_en"]
    reason_ta = rec["reason_ta"]

    # Deficiencies alerts
    deficiencies = []
    if n_status == "Low": deficiencies.append("Nitrogen (N)")
    if p_status == "Low": deficiencies.append("Phosphorus (P)")
    if k_status == "Low": deficiencies.append("Potassium (K)")

    if deficiencies:
        def_str_en = " and ".join(deficiencies)
        reason_en = f"{def_str_en} deficiency detected from soil characteristics. Recommended applying {rec_fert} as primary source and {org_fert} for long-term health."
        
        # Translating deficiencies to Tamil
        def_map_ta = {"Nitrogen (N)": "நைட்ரஜன் (N)", "Phosphorus (P)": "பாஸ்பரஸ் (P)", "Potassium (K)": "பொட்டாசியம் (K)"}
        def_ta_list = [def_map_ta[d] for d in deficiencies]
        def_str_ta = " மற்றும் ".join(def_ta_list)
        reason_ta = f"மண்ணில் {def_str_ta} குறைபாடு கண்டறியப்பட்டுள்ளது. தாவர வளர்ச்சிக்கு முதன்மையாக {rec_fert}-ஐயும், நீண்ட கால மண்ணின் ஆரோக்கியத்திற்கு {org_fert}-ஐயும் பயன்படுத்த பரிந்துரைக்கப்படுகிறது."
    else:
        reason_en = f"Optimal NPK balance. Maintain soil quality by applying {rec_fert} during the {stage} using {method} method."
        reason_ta = f"மண்ணில் NPK ஊட்டச்சத்து சமநிலை சிறப்பாக உள்ளது. {stage} காலத்தில் {method} முறையில் {rec_fert} உரம் இட்டு மண்ணின் வளத்தை பராமரிக்கவும்."

    return {
        "crop": crop,
        "soil_type": soil_type,
        "soil_health": soil_health,
        "fertility_score": score,
        "suitable_fertilizer": rec_fert,
        "secondary_fertilizer": sec_fert,
        "organic_alternative": org_fert,
        "application_method": method,
        "application_stage": stage,
        "soil_moisture": round(moisture, 1),
        "ph_value": round(ph, 2),
        "nutrients": {
            "nitrogen": {"value": round(n, 1), "status": n_status},
            "phosphorus": {"value": round(p, 1), "status": p_status},
            "potassium": {"value": round(k, 1), "status": k_status},
            "ph": {"value": round(ph, 2), "status": "Neutral" if 6.0 <= ph <= 7.5 else ("Acidic" if ph < 6.0 else "Alkaline")}
        },
        "reason_en": reason_en,
        "reason_ta": reason_ta
    }
