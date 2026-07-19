import urllib.request
import json
import time

def test_api():
    print("Waiting for FastAPI server to initialize...")
    time.sleep(3) # Wait for server to start

    # Test Prediction
    url_predict = "http://127.0.0.1:8000/api/predict-crop"
    data_predict = {
        "district": "THANJAVUR",
        "season": "SAMBA",
        "area": 5.0
    }
    
    print("\n--- Testing Crop Prediction Endpoint ---")
    req_predict = urllib.request.Request(
        url_predict,
        data=json.dumps(data_predict).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req_predict) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            print("Response Status: Success")
            print(f"Recommended Crop : {res_data['recommended_crop']}")
            print(f"Expected Yield   : {res_data['expected_yield']} Tons/Ha")
            print(f"Estimated Profit : ₹{res_data['estimated_profit']:,}")
            print(f"Model Used       : {res_data['model_name']} ({res_data['model_accuracy']}% Acc)")
            print(f"Reason (EN)      : {res_data['reason_en']}")
            print(f"Reason (TA)      : {res_data['reason_ta']}")
    except Exception as e:
        print(f"Prediction Request Failed: {str(e)}")

    # Test Fertilizer
    url_fertilizer = "http://127.0.0.1:8000/api/recommend-fertilizer"
    data_fertilizer = {
        "crop": "RICE",
        "soil_type": "Wet"
    }
    
    print("\n--- Testing Fertilizer Recommendation Endpoint ---")
    req_fert = urllib.request.Request(
        url_fertilizer,
        data=json.dumps(data_fertilizer).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req_fert) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            print("Response Status: Success")
            print(f"Suitable Fertilizer: {res_data['suitable_fertilizer']}")
            print(f"Organic Alternative : {res_data['organic_alternative']}")
            print(f"Application Stage   : {res_data['application_stage']}")
            print(f"Reason (EN)         : {res_data['reason_en']}")
            print(f"Reason (TA)         : {res_data['reason_ta']}")
    except Exception as e:
        print(f"Fertilizer Request Failed: {str(e)}")

if __name__ == "__main__":
    test_api()
