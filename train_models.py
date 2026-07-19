import sys
import os

# Append current directory and 'app' to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

from app.db import seed_database
from app.ml import train_models

if __name__ == "__main__":
    print("=============================================================")
    print("  AgriVision AI - Seeding Database & Machine Learning Setup  ")
    print("=============================================================")
    
    # 1. Seed offline database
    seed_database()
    
    # 2. Train and select the best ML models
    acc, mae = train_models()
    
    print("=============================================================")
    print("                  Setup Completed Successfully               ")
    print("=============================================================")
    print(f" Selected Classifier Accuracy : {acc * 100:.2f}%")
    print(f" Selected Regressor MAE        : {mae:.4f} Tons/Ha")
    print("=============================================================")
