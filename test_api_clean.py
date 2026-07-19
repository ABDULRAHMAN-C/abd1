import urllib.request
import json
import time
import sys

# Ensure stdout handles unicode representation without throwing charmap exceptions on Windows
sys.stdout.reconfigure(encoding='utf-8')

def test_api():
    print("Waiting 1 second for Uvicorn server...")
    time.sleep(1)

    url_predict = "http://127.0.0.1:8000/api/predict-crop"
    
    # Test Thanjavur (Samba)
    print("\n=============================================")
    print("Testing Crop Prediction: THANJAVUR during SAMBA")
    print("=============================================")
    data = {"district": "THANJAVUR", "season": "SAMBA", "area": 10.0}
    
    req = urllib.request.Request(
        url_predict,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            res = json.loads(response.read().decode("utf-8"))
            print(f"Recommended Crop : {res['recommended_crop']}")
            print(f"Expected Yield   : {res['expected_yield']} Tons/Ha")
            print(f"Projected Profit : INR {res['estimated_profit']:,.2f}")
            print(f"Accuracy Metric  : {res['model_accuracy']}%")
            print("\nAlternatives evaluated and ranked:")
            for alt in res.get("alternatives", []):
                print(f" - Crop: {alt['crop']} | Yield: {alt['expected_yield']} T/Ha | Profit: INR {alt['estimated_profit']:,.2f}")
    except Exception as e:
        print(f"Failed: {str(e)}")

    # Test Erode (Summer)
    print("\n=============================================")
    print("Testing Crop Prediction: ERODE during SUMMER")
    print("=============================================")
    data_erode = {"district": "ERODE", "season": "SUMMER", "area": 10.0}
    
    req_erode = urllib.request.Request(
        url_predict,
        data=json.dumps(data_erode).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    
    try:
        with urllib.request.urlopen(req_erode) as response:
            res = json.loads(response.read().decode("utf-8"))
            print(f"Recommended Crop : {res['recommended_crop']}")
            print(f"Expected Yield   : {res['expected_yield']} Tons/Ha")
            print(f"Projected Profit : INR {res['estimated_profit']:,.2f}")
            print("\nAlternatives evaluated and ranked:")
            for alt in res.get("alternatives", []):
                print(f" - Crop: {alt['crop']} | Yield: {alt['expected_yield']} T/Ha | Profit: INR {alt['estimated_profit']:,.2f}")
    except Exception as e:
        print(f"Failed: {str(e)}")

if __name__ == "__main__":
    test_api()
