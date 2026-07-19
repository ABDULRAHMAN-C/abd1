import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

# Classifiers
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Regressors
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from app.db import get_db

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "best_crop_model.joblib")
REGRESSOR_PATH = os.path.join(MODEL_DIR, "best_yield_model.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.joblib")

def get_season_climate_adjustments(season_name):
    """
    Returns deterministic climate adjustment factors based on seasonal patterns in Tamil Nadu.
    """
    s = str(season_name).strip().upper()
    if s == "SUMMER":
        return {"temp_diff": 3.5, "hum_diff": -15.0, "rain_factor": 0.15, "moisture_diff": -15.0}
    elif s == "WINTER":
        return {"temp_diff": -3.5, "hum_diff": -5.0, "rain_factor": 0.20, "moisture_diff": -5.0}
    elif s == "SAMBA":  # North-East Monsoon (primary rice season)
        return {"temp_diff": -1.0, "hum_diff": 12.0, "rain_factor": 1.30, "moisture_diff": 15.0}
    elif s == "KURUVAI":  # South-West Monsoon
        return {"temp_diff": 1.5, "hum_diff": 8.0, "rain_factor": 0.90, "moisture_diff": 5.0}
    elif s == "NAVARAI":  # Dry/Irrigated
        return {"temp_diff": 0.5, "hum_diff": -8.0, "rain_factor": 0.25, "moisture_diff": -8.0}
    elif s == "KHARIF":
        return {"temp_diff": 1.0, "hum_diff": 8.0, "rain_factor": 1.10, "moisture_diff": 8.0}
    elif s == "RABI":
        return {"temp_diff": -2.0, "hum_diff": -2.0, "rain_factor": 0.40, "moisture_diff": -2.0}
    else:  # WHOLE YEAR or fallback
        return {"temp_diff": 0.0, "hum_diff": 0.0, "rain_factor": 1.0, "moisture_diff": 0.0}

def load_and_merge_data():
    db = get_db()
    
    ch_docs = db["CropHistory"].find()
    rf_docs = db["Rainfall"].find()
    lu_docs = db["LandUse"].find()
    soil_docs = db["Soil"].find()
    
    if not ch_docs:
        raise ValueError("CropHistory collection is empty. Seed database first.")
        
    df_ch = pd.DataFrame(ch_docs)
    df_rf = pd.DataFrame(rf_docs) if rf_docs else pd.DataFrame()
    df_lu = pd.DataFrame(lu_docs) if lu_docs else pd.DataFrame()
    df_soil = pd.DataFrame(soil_docs) if soil_docs else pd.DataFrame()
    
    # Normalize district names
    df_ch["district"] = df_ch["district"].astype(str).str.strip().str.upper()
    if not df_rf.empty:
        df_rf["district"] = df_rf["district"].astype(str).str.strip().str.upper()
    if not df_lu.empty:
        df_lu["district"] = df_lu["district"].astype(str).str.strip().str.upper()
    if not df_soil.empty:
        df_soil["district"] = df_soil["district"].astype(str).str.strip().str.upper()
        
    # Merge datasets
    df_merged = df_ch.copy()
    
    if not df_rf.empty:
        df_merged = pd.merge(df_merged, df_rf[["district", "total_actual"]], on="district", how="left")
    else:
        df_merged["total_actual"] = 900.0  # default
        
    if not df_lu.empty:
        df_merged = pd.merge(df_merged, df_lu[["district", "cropping_intensity_pct"]], on="district", how="left")
    else:
        df_merged["cropping_intensity_pct"] = 120.0
        
    if not df_soil.empty:
        df_merged = pd.merge(df_merged, df_soil[["district", "nitrogen", "phosphorus", "potassium", "ph", "moisture", "temperature", "humidity"]], on="district", how="left")
    else:
        # Defaults
        df_merged["nitrogen"] = 90.0
        df_merged["phosphorus"] = 40.0
        df_merged["potassium"] = 160.0
        df_merged["ph"] = 6.5
        df_merged["moisture"] = 35.0
        df_merged["temperature"] = 28.0
        df_merged["humidity"] = 70.0
        
    # Clean NaN values
    # Drop rows where target is invalid
    df_merged = df_merged.dropna(subset=["crop", "yield"])
    df_merged = df_merged[df_merged["yield"] > 0]
    
    # Fill remaining columns with means
    for col in ["total_actual", "cropping_intensity_pct", "nitrogen", "phosphorus", "potassium", "ph", "moisture", "temperature", "humidity"]:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna(df_merged[col].mean())
            
    # Remove duplicates
    df_merged = df_merged.drop_duplicates()
    
    # We want to synthesize realistic climate values based on the row's season
    # to avoid having static weather/soil values for the same district across different seasons.
    # Adjust Rainfall, Temperature, Humidity, Moisture based on season:
    def adjust_row(row):
        adj = get_season_climate_adjustments(row["season"])
        row["temperature"] = max(15.0, min(45.0, row["temperature"] + adj["temp_diff"]))
        row["humidity"] = max(10.0, min(100.0, row["humidity"] + adj["hum_diff"]))
        row["total_actual"] = max(50.0, row["total_actual"] * adj["rain_factor"])
        row["moisture"] = max(5.0, min(100.0, row["moisture"] + adj["moisture_diff"]))
        return row

    df_merged = df_merged.apply(adjust_row, axis=1)
    
    return df_merged

def train_models():
    print("Loading and preparing training data...")
    df = load_and_merge_data()
    
    features = [
        "district", "season", "area", "total_actual", "cropping_intensity_pct", 
        "nitrogen", "phosphorus", "potassium", "ph", "moisture", "temperature", "humidity"
    ]
    
    # Preprocessors
    district_encoder = LabelEncoder()
    season_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    
    # Fit encoders
    # Ensure unseen classes are handled by adding 'UNKNOWN'
    df["district"] = df["district"].astype(str).str.strip().str.upper()
    df["season"] = df["season"].astype(str).str.strip().str.upper()
    df["crop"] = df["crop"].astype(str).str.strip().str.upper()
    
    district_encoder.fit(list(df["district"].unique()) + ["UNKNOWN"])
    season_encoder.fit(list(df["season"].unique()) + ["UNKNOWN"])
    crop_encoder.fit(list(df["crop"].unique()) + ["UNKNOWN"])
    
    # Map back to df
    X_raw = df[features].copy()
    X_raw["district"] = district_encoder.transform(X_raw["district"])
    X_raw["season"] = season_encoder.transform(X_raw["season"])
    
    # Targets
    y_crop_raw = df["crop"]
    y_crop = crop_encoder.transform(y_crop_raw)
    y_yield = df["yield"].values
    
    # Fit numerical scaler
    numerical_features = ["area", "total_actual", "cropping_intensity_pct", "nitrogen", "phosphorus", "potassium", "ph", "moisture", "temperature", "humidity"]
    scaler = StandardScaler()
    scaler.fit(X_raw[numerical_features])
    
    # Transform
    X_scaled = X_raw.copy()
    X_scaled[numerical_features] = scaler.transform(X_raw[numerical_features])
    
    # Train-test split
    X_train, X_test, y_crop_train, y_crop_test, y_yield_train, y_yield_test = train_test_split(
        X_scaled, y_crop, y_yield, test_size=0.2, random_state=42
    )
    
    # ------------------
    # Module 1: Crop Recommendation (Classification)
    # ------------------
    print("\nTraining Classifiers for Crop Recommendation...")
    classifiers = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }
    
    best_clf_name = None
    best_clf_acc = -1
    best_clf = None
    
    for name, clf in classifiers.items():
        try:
            clf.fit(X_train, y_crop_train)
            preds = clf.predict(X_test)
            acc = accuracy_score(y_crop_test, preds)
            print(f"Classifier: {name} | Test Accuracy: {acc*100:.2f}%")
            if acc > best_clf_acc:
                best_clf_acc = acc
                best_clf_name = name
                best_clf = clf
        except Exception as e:
            print(f"Error training classifier {name}: {str(e)}")
            
    print(f"Selected Best Classifier: {best_clf_name} with Accuracy {best_clf_acc*100:.2f}%")
    
    # ------------------
    # Module 2: Yield Prediction (Regression)
    # ------------------
    # For predicting yield, the input should also include the Crop!
    # Let's add crop to the regressor's features
    X_reg_raw = X_raw.copy()
    X_reg_raw["crop"] = y_crop
    
    # Re-fit numerical scaler for regressor if needed, or just append the one-hot/encoded crop
    # Let's keep it simple: we scale numeric features, and leave encoded categoricals as-is
    X_reg_scaled = X_reg_raw.copy()
    X_reg_scaled[numerical_features] = scaler.transform(X_reg_raw[numerical_features])
    
    X_reg_train, X_reg_test, y_yield_train, y_yield_test = train_test_split(
        X_reg_scaled, y_yield, test_size=0.2, random_state=42
    )
    
    print("\nTraining Regressors for Yield Prediction...")
    regressors = {
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=50, random_state=42),
        "Decision Tree": DecisionTreeRegressor(random_state=42)
    }
    
    best_reg_name = None
    best_reg_mae = float("inf")
    best_reg = None
    
    for name, reg in regressors.items():
        try:
            reg.fit(X_reg_train, y_yield_train)
            preds = reg.predict(X_reg_test)
            mae = mean_absolute_error(y_yield_test, preds)
            r2 = r2_score(y_yield_test, preds)
            print(f"Regressor: {name} | Test MAE: {mae:.4f} Tons/Ha | R2 Score: {r2:.4f}")
            if mae < best_reg_mae:
                best_reg_mae = mae
                best_reg_name = name
                best_reg = reg
        except Exception as e:
            print(f"Error training regressor {name}: {str(e)}")
            
    print(f"Selected Best Regressor: {best_reg_name} with MAE {best_reg_mae:.4f} Tons/Ha")
    
    # Save best models
    joblib.dump(best_clf, CLASSIFIER_PATH)
    joblib.dump(best_reg, REGRESSOR_PATH)
    
    # Save preprocessors and encoders
    joblib.dump({
        "features": features,
        "numerical_features": numerical_features,
        "district_classes": district_encoder.classes_.tolist(),
        "season_classes": season_encoder.classes_.tolist(),
        "crop_classes": crop_encoder.classes_.tolist(),
        "scaler": scaler,
        "best_clf_name": best_clf_name,
        "best_clf_acc": best_clf_acc,
        "best_reg_name": best_reg_name,
        "best_reg_mae": best_reg_mae
    }, METADATA_PATH)
    
    print("\nModel training workflow completed. All model joblibs saved successfully.")
    return best_clf_acc, best_reg_mae

def get_matching_seasons(user_season):
    s = str(user_season).strip().upper()
    if s == "SAMBA":
        return ["SAMBA", "RABI", "KHARIF", "WHOLE YEAR"]
    elif s == "KURUVAI":
        return ["KURUVAI", "KHARIF", "SUMMER", "WHOLE YEAR"]
    elif s == "NAVARAI":
        return ["NAVARAI", "RABI", "WINTER", "WHOLE YEAR"]
    elif s == "SUMMER":
        return ["SUMMER", "KHARIF", "WHOLE YEAR"]
    elif s == "WINTER":
        return ["WINTER", "RABI", "WHOLE YEAR"]
    elif s == "KHARIF":
        return ["KHARIF", "WHOLE YEAR"]
    elif s == "RABI":
        return ["RABI", "WHOLE YEAR"]
    else:
        return [s, "WHOLE YEAR"]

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

def predict_crop_and_yield(district, season, area):
    """
    Performs real-time prediction using the best models.
    """
    db = get_db()
    district_upper = str(district).strip().upper()
    season_upper = str(season).strip().upper()
    
    # 1. Lookup default environment parameters for this district
    soil_profile = db["Soil"].find_one({"district": district_upper})
    if not soil_profile:
        # Fallback profile
        soil_profile = {
            "nitrogen": 80.0, "phosphorus": 35.0, "potassium": 150.0,
            "ph": 6.5, "moisture": 30.0, "rainfall": 800.0,
            "temperature": 27.0, "humidity": 70.0
        }
        
    land_profile = db["LandUse"].find_one({"district": district_upper})
    cropping_intensity = land_profile["cropping_intensity_pct"] if land_profile else 120.0
    
    # Adjust variables based on user selected season
    adj = get_season_climate_adjustments(season_upper)
    temp = max(15.0, min(45.0, soil_profile["temperature"] + adj["temp_diff"]))
    hum = max(10.0, min(100.0, soil_profile["humidity"] + adj["hum_diff"]))
    rain = max(50.0, soil_profile["rainfall"] * adj["rain_factor"])
    moisture = max(5.0, min(100.0, soil_profile["moisture"] + adj["moisture_diff"]))
    
    # 2. Resolve candidates actually grown in this district and season
    matching_seasons = get_matching_seasons(season_upper)
    ch_records = db["CropHistory"].find({"district": district_upper})
    
    candidate_crops = set()
    for rec in ch_records:
        rec_season = str(rec.get("season", "")).strip().upper()
        crop_name = str(rec.get("crop", "")).strip().upper()
        # Exclude tree crops recorded in numbers of nuts rather than tons
        if "COCONUT" in crop_name or "ARECANUT" in crop_name or "CASHEWNUT" in crop_name:
            continue
        if rec_season in matching_seasons:
            candidate_crops.add(crop_name)
            
    # Fallback 1: Any crops historically grown in this district (excluding tree crops)
    if not candidate_crops:
        for rec in ch_records:
            crop_name = str(rec.get("crop", "")).strip().upper()
            if "COCONUT" in crop_name or "ARECANUT" in crop_name or "CASHEWNUT" in crop_name:
                continue
            candidate_crops.add(crop_name)
            
    # Fallback 2: General default crops list
    if not candidate_crops:
        candidate_crops = {"RICE", "GROUNDNUT", "MAIZE", "SUGARCANE", "BANANA", "TURMERIC", "COTTON", "MILLETS", "PULSES"}
        
    # 3. Check if models are loaded
    if not os.path.exists(CLASSIFIER_PATH) or not os.path.exists(REGRESSOR_PATH) or not os.path.exists(METADATA_PATH):
        raise FileNotFoundError("Trained models not found. Please train models first.")
        
    clf = joblib.load(CLASSIFIER_PATH)
    reg = joblib.load(REGRESSOR_PATH)
    meta = joblib.load(METADATA_PATH)
    
    # Build encoders
    district_encoder = LabelEncoder()
    district_encoder.classes_ = np.array(meta["district_classes"])
    
    season_encoder = LabelEncoder()
    season_encoder.classes_ = np.array(meta["season_classes"])
    
    crop_encoder = LabelEncoder()
    crop_encoder.classes_ = np.array(meta["crop_classes"])
    
    scaler = meta["scaler"]
    
    # Prepare classifier inputs
    dist_enc = district_encoder.transform([district_upper if district_upper in meta["district_classes"] else "UNKNOWN"])[0]
    seas_enc = season_encoder.transform([season_upper if season_upper in meta["season_classes"] else "UNKNOWN"])[0]
    
    # Prepare base inputs for numeric scaling
    input_dict = {
        "district": dist_enc,
        "season": seas_enc,
        "area": float(area),
        "total_actual": float(rain),
        "cropping_intensity_pct": float(cropping_intensity),
        "nitrogen": float(soil_profile["nitrogen"]),
        "phosphorus": float(soil_profile["phosphorus"]),
        "potassium": float(soil_profile["potassium"]),
        "ph": float(soil_profile["ph"]),
        "moisture": float(moisture),
        "temperature": float(temp),
        "humidity": float(hum)
    }
    
    df_in = pd.DataFrame([input_dict])
    
    # Scale numerical variables
    numerical_features = meta["numerical_features"]
    df_in_scaled = df_in.copy()
    df_in_scaled[numerical_features] = scaler.transform(df_in[numerical_features])
    
    # 4. Evaluate each candidate crop using the Yield Regressor
    evaluated_crops = []
    
    for crop_name in candidate_crops:
        crop_clean = crop_name.strip().upper()
        # Skip if the crop class was never seen during model training
        if crop_clean not in meta["crop_classes"]:
            continue
            
        crop_enc_val = crop_encoder.transform([crop_clean])[0]
        
        # Prepare Regressor input (includes crop!)
        df_in_scaled_reg = df_in_scaled.copy()
        df_in_scaled_reg["crop"] = crop_enc_val
        
        # Predict Yield
        expected_yield = float(reg.predict(df_in_scaled_reg)[0])
        if expected_yield <= 0:
            expected_yield = 0.5 # Default minimum yield in tons/ha
            
        # Calculate economics
        eco = CROP_ECONOMICS.get(crop_clean, CROP_ECONOMICS["DEFAULT"])
        expected_production = expected_yield * area
        revenue = expected_production * eco["price"]
        total_cost = area * eco["cost"]
        profit = revenue - total_cost
        
        evaluated_crops.append({
            "crop": crop_clean,
            "expected_yield": expected_yield,
            "expected_production": expected_production,
            "estimated_profit": profit,
            "total_cost": total_cost,
            "gross_revenue": revenue
        })
        
    # Sort evaluated crops by estimated profit (descending)
    if not evaluated_crops:
        # Fallback to single classifier prediction if no candidates could be evaluated
        crop_class_encoded = clf.predict(df_in_scaled)[0]
        predicted_crop = crop_encoder.inverse_transform([crop_class_encoded])[0].upper()
        expected_yield = 2.0
        
        eco = CROP_ECONOMICS.get(predicted_crop, CROP_ECONOMICS["DEFAULT"])
        expected_production = expected_yield * area
        revenue = expected_production * eco["price"]
        total_cost = area * eco["cost"]
        profit = revenue - total_cost
        
        evaluated_crops.append({
            "crop": predicted_crop,
            "expected_yield": expected_yield,
            "expected_production": expected_production,
            "estimated_profit": profit,
            "total_cost": total_cost,
            "gross_revenue": revenue
        })
        
    evaluated_crops = sorted(evaluated_crops, key=lambda x: x["estimated_profit"], reverse=True)
    
    best_option = evaluated_crops[0]
    predicted_crop = best_option["crop"]
    expected_yield = best_option["expected_yield"]
    
    # Retrieve confidence score from Classifier
    confidence = 0.85
    try:
        best_crop_class = crop_encoder.transform([predicted_crop])[0]
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(df_in_scaled)[0]
            confidence = float(probs[best_crop_class]) if best_crop_class < len(probs) else 0.85
    except Exception:
        pass
        
    return {
        "predicted_crop": predicted_crop.upper(),
        "expected_yield": round(expected_yield, 2),
        "confidence_score": round(confidence, 2),
        "model_name": meta["best_reg_name"],
        "accuracy": round(float(meta["best_clf_acc"]), 4),
        "environmental_params": {
            "nitrogen": round(float(soil_profile["nitrogen"]), 1),
            "phosphorus": round(float(soil_profile["phosphorus"]), 1),
            "potassium": round(float(soil_profile["potassium"]), 1),
            "ph": round(float(soil_profile["ph"]), 2),
            "moisture": round(float(moisture), 1),
            "rainfall": round(float(rain), 1),
            "temperature": round(float(temp), 1),
            "humidity": round(float(hum), 1),
            "cropping_intensity": round(float(cropping_intensity), 1)
        },
        "alternatives": [
            {
                "crop": item["crop"],
                "expected_yield": round(item["expected_yield"], 2),
                "expected_production": round(item["expected_production"], 2),
                "estimated_profit": round(item["estimated_profit"], 2)
            } for item in evaluated_crops[:5]
        ]
    }

