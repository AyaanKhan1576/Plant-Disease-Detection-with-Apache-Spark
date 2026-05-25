#!/usr/bin/env python3
"""
Quick Verification Script for Plant Disease Detection Pipeline

Validates:
- Model loading and inference
- Data integrity
- MongoDB connectivity
- Prediction output format
"""

import sys
import os
from pathlib import Path
import json
import numpy as np

def check_environment():
    """Verify Python environment."""
    print("\n" + "="*60)
    print("1. ENVIRONMENT CHECK")
    print("="*60)
    
    try:
        import pyspark
        print(f"✓ PySpark: {pyspark.__version__}")
    except ImportError:
        print("✗ PySpark not installed")
        return False
    
    try:
        import pymongo
        print(f"✓ PyMongo: {pymongo.__version__}")
    except ImportError:
        print("✗ PyMongo not installed")
        return False
    
    try:
        import streamlit
        print(f"✓ Streamlit: {streamlit.__version__}")
    except ImportError:
        print("✗ Streamlit not installed")
        return False
    
    print(f"✓ Python: {sys.version.split()[0]}")
    return True

def check_models():
    """Verify trained models exist."""
    print("\n" + "="*60)
    print("2. MODEL ARTIFACTS CHECK")
    print("="*60)
    
    models_dir = Path("models_output")
    if not models_dir.exists():
        print(f"✗ models_output/ directory not found")
        return False
    
    lr_models = list(models_dir.glob("logistic_regression_*"))
    rf_models = list(models_dir.glob("random_forest_*"))
    
    print(f"✓ Logistic Regression models: {len(lr_models)}")
    for m in sorted(lr_models)[-2:]:
        print(f"    - {m.name}")
    
    print(f"✓ Random Forest models: {len(rf_models)}")
    for m in sorted(rf_models)[-1:]:
        print(f"    - {m.name}")
    
    return len(lr_models) > 0 and len(rf_models) > 0

def check_data():
    """Verify training data."""
    print("\n" + "="*60)
    print("3. TRAINING DATA CHECK")
    print("="*60)
    
    parquet_dir = Path("parquet")
    
    checks = [
        ("images_metadata", parquet_dir / "images_metadata"),
        ("feature_vectors", parquet_dir / "feature_vectors"),
        ("train_data", parquet_dir / "train_data"),
        ("test_data", parquet_dir / "test_data"),
    ]
    
    for name, path in checks:
        if path.exists():
            print(f"✓ {name:20s} exists")
        else:
            print(f"✗ {name:20s} missing")
            return False
    
    return True

def check_mongodb():
    """Verify MongoDB data."""
    print("\n" + "="*60)
    print("4. MONGODB CHECK")
    print("="*60)
    
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
        db = client["plant_disease_db"]
        
        # Try to get collection counts
        img_count = db.images_metadata.count_documents({})
        feat_count = db.feature_vectors.count_documents({})
        model_count = db.model_metadata.count_documents({})
        
        print(f"✓ MongoDB connected")
        print(f"  - images_metadata:  {img_count:,} records")
        print(f"  - feature_vectors:  {feat_count:,} records")
        print(f"  - model_metadata:   {model_count:,} records")
        
        if img_count > 10000 and feat_count > 10000:
            print(f"✓ Data volume looks good")
            return True
        else:
            print(f"⚠ Low data volume (expected 50K+)")
            return False
            
    except Exception as e:
        print(f"✗ MongoDB error: {str(e)[:80]}")
        return False

def check_model_loading():
    """Test model loading and inference."""
    print("\n" + "="*60)
    print("5. MODEL LOADING & INFERENCE TEST")
    print("="*60)
    
    try:
        from src.utils.spark_manager import SparkManager
        from pyspark.ml.classification import RandomForestClassificationModel, LogisticRegressionModel
        from pyspark.ml import PipelineModel
        from pyspark.ml.functions import array_to_vector
        from pyspark.sql import functions as F
        
        session = SparkManager.get_session()
        print(f"✓ Spark session created (v{session.version})")
        
        models_dir = Path("models_output")
        
        # Test RF loading
        rf_path = sorted(list(models_dir.glob("random_forest_*")))[-1]
        rf_model = RandomForestClassificationModel.load(str(rf_path))
        print(f"✓ Random Forest model loaded")
        
        # Test LR loading
        lr_path = sorted(list(models_dir.glob("logistic_regression_*")))[-1]
        lr_model = LogisticRegressionModel.load(str(lr_path))
        print(f"✓ Logistic Regression model loaded")
        
        # Test inference with dummy data
        dummy_features = np.random.rand(4096).astype(np.float32)
        feature_array = F.array(*[F.lit(float(x)) for x in dummy_features.tolist()])
        pred_df = session.range(1).select(
            array_to_vector(feature_array).alias("features")
        )
        
        # RF prediction
        rf_result = rf_model.transform(pred_df).collect()
        rf_pred = int(rf_result[0].prediction)
        rf_conf = float(max(rf_result[0].probability))
        print(f"✓ RF Inference: Class {rf_pred:2d}, Confidence: {rf_conf*100:5.1f}%")
        
        # LR prediction
        lr_result = lr_model.transform(pred_df).collect()
        lr_pred = int(lr_result[0].prediction)
        lr_conf = float(max(lr_result[0].probability))
        print(f"✓ LR Inference: Class {lr_pred:2d}, Confidence: {lr_conf*100:5.1f}%")
        
        session.stop()
        
        if 0 <= rf_pred < 38 and 0 <= lr_pred < 38:
            print(f"✓ Predictions in valid range [0-37]")
            return True
        else:
            print(f"✗ Invalid prediction range")
            return False
            
    except Exception as e:
        print(f"✗ Model test error: {str(e)[:80]}")
        import traceback
        traceback.print_exc()
        return False

def check_classes():
    """Show class mappings."""
    print("\n" + "="*60)
    print("6. CLASS MAPPING (38 Total)")
    print("="*60)
    
    data_dir = Path("data/plantvillage_no_background")
    if not data_dir.exists():
        print(f"✗ Data directory not found")
        return False
    
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    print(f"\n✓ Found {len(classes)} classes:\n")
    
    for i, cls in enumerate(classes):
        plant_disease = cls.split("___")
        if len(plant_disease) == 2:
            plant, condition = plant_disease
            status = "HEALTHY" if condition.lower() == "healthy" else "DISEASE"
            print(f"  Class {i:2d}: {plant:15s} → {condition:30s} [{status}]")
    
    return True

def main():
    """Run all checks."""
    print("\n" + "█"*60)
    print("█  PLANT DISEASE DETECTION - VERIFICATION SUITE")
    print("█"*60)
    
    results = {
        "Environment": check_environment(),
        "Models": check_models(),
        "Data": check_data(),
        "MongoDB": check_mongodb(),
        "Inference": check_model_loading(),
        "Classes": check_classes(),
    }
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for check, result in results.items():
        symbol = "✓" if result else "✗"
        print(f"{symbol} {check}")
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All checks passed! System is ready for predictions.")
        return 0
    else:
        print(f"\n⚠  {total - passed} check(s) failed. See details above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
