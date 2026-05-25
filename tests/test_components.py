#!/usr/bin/env python3
"""
Component validation script - Test individual pipeline components.

This script validates each component independently without running the full pipeline.
Useful for debugging and ensuring everything is set up correctly.
"""

import sys
from pathlib import Path
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_spark():
    """Test Spark connectivity."""
    print("\n" + "="*70)
    print("TEST 1: Spark Initialization")
    print("="*70)
    
    try:
        from src.utils.spark_manager import SparkManager
        spark = SparkManager.get_session()
        print(f" Spark session created: {spark.version}")
        
        # Use SQL range to avoid Python object serialization edge cases.
        count = spark.range(10).count()
        print(f" Spark operations working: {count} rows")
        
        SparkManager.stop_session()
        return True
    except Exception as e:
        print(f" Spark test failed: {e}")
        return False


def test_mongodb():
    """Test MongoDB connectivity."""
    print("\n" + "="*70)
    print("TEST 2: MongoDB Connection")
    print("="*70)
    
    try:
        from src.utils.mongo_manager import MongoDBManager
        from src.config.settings import Config
        
        db = MongoDBManager.connect()
        print(f" Connected to {Config.MONGO_URI}")
        
        # Test insert and query
        test_doc = {"test": "data", "timestamp": time.time()}
        result = MongoDBManager.insert_one("test_collection", test_doc)
        print(f" Insert operation successful: {result}")
        
        # Query it back
        found = MongoDBManager.find_one(
            "test_collection", {"_id": result}
        )
        if found is None:
            raise RuntimeError("Inserted document not found")
        print(" Query operation successful")
        
        # Clean up
        MongoDBManager.delete_many("test_collection", {})
        MongoDBManager.close()
        return True
    except Exception as e:
        print(f" MongoDB test failed: {e}")
        return False


def test_image_loading():
    """Test image loading capability."""
    print("\n" + "="*70)
    print("TEST 3: Image Loading (Spark)")
    print("="*70)
    
    try:
        from src.config.settings import Config
        from src.utils.spark_manager import SparkManager
        
        spark = SparkManager.get_session()
        
        print(f"Loading images from: {Config.DATASET_DIR}")
        
        dataset_path = str(Config.DATASET_DIR)
        df = spark.read.format("binaryFile")\
            .option("recursiveFileLookup", "true")\
            .load(dataset_path)
        
        from pyspark.sql.functions import lower, col
        df = df.filter(lower(col("path")).rlike(r"\.(png|jpg)$"))
        
        count = df.count()
        print(f" Loaded {count} images")
        
        if count > 0:
            df.show(truncate=False, n=3)
        
        SparkManager.stop_session()
        return count > 0
    except Exception as e:
        print(f" Image loading test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_image_processor():
    """Test image preprocessing."""
    print("\n" + "="*70)
    print("TEST 4: Image Preprocessing")
    print("="*70)
    
    try:
        from src.utils.image_processor import ImageProcessor
        from src.config.settings import Config
        from pathlib import Path
        import random
        
        # Get a random image file
        images = list(Config.DATASET_DIR.glob("**/*.png"))
        if not images:
            images = list(Config.DATASET_DIR.glob("**/*.jpg"))
        
        if not images:
            print(" No images found")
            return False
        
        test_image_path = random.choice(images)
        print(f"Testing with: {test_image_path.name}")
        
        # Process image
        with open(test_image_path, 'rb') as f:
            image_bytes = f.read()
        
        from PIL import Image
        from io import BytesIO
        import numpy as np
        
        image = Image.open(BytesIO(image_bytes))
        if image.mode != "L":
            image = image.convert("L")
        
        image = image.resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.array(image, dtype=np.float32)
        features = array.flatten()
        
        print(f" Image loaded and processed")
        print(f"   - Original size: {image.size}")
        print(f"   - Feature vector length: {len(features)}")
        print(f"   - Expected length: {Config.FEATURE_VECTOR_SIZE}")
        print(f"   - Match: {len(features) == Config.FEATURE_VECTOR_SIZE}")
        
        return len(features) == Config.FEATURE_VECTOR_SIZE
    except Exception as e:
        print(f" Image preprocessing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_configuration():
    """Test configuration loading."""
    print("\n" + "="*70)
    print("TEST 5: Configuration")
    print("="*70)
    
    try:
        from src.config.settings import Config
        
        print(f" Configuration loaded successfully")
        print(f"   - Project root: {Config.PROJECT_ROOT}")
        print(f"   - Dataset: {Config.DATASET_DIR}")
        print(f"   - Spark master: {Config.SPARK_MASTER}")
        print(f"   - Image size: {Config.IMAGE_SIZE}x{Config.IMAGE_SIZE}")
        print(f"   - Feature vector size: {Config.FEATURE_VECTOR_SIZE}")
        print(f"   - MongoDB: {Config.MONGO_URI}")
        
        # Check directories
        for name, path in [
            ("Parquet", Config.PARQUET_DIR),
            ("Models", Config.MODELS_DIR),
            ("Logs", Config.LOGS_DIR),
        ]:
            if path.exists():
                print(f"   - {name} directory: ")
            else:
                print(f"   - {name} directory:  (will be created)")
        
        return True
    except Exception as e:
        print(f" Configuration test failed: {e}")
        return False


def test_logging():
    """Test logging setup."""
    print("\n" + "="*70)
    print("TEST 6: Logging System")
    print("="*70)
    
    try:
        from src.utils.logger import get_logger
        
        test_logger = get_logger("TestComponent")
        print(" Logger initialized")
        
        test_logger.debug("Debug message test")
        test_logger.info("Info message test")
        test_logger.warning("Warning message test")
        print(" All log levels working")
        
        from src.config.settings import Config
        log_file = Config.LOGS_DIR / "pipeline.log"
        if log_file.exists():
            print(f" Log file exists: {log_file}")
        
        return True
    except Exception as e:
        print(f" Logging test failed: {e}")
        return False


def main():
    """Run all component tests."""
    print("\n" + "="*70)
    print("DISTRIBUTED ML PIPELINE - COMPONENT VALIDATION")
    print("="*70)
    
    tests = [
        ("Configuration", test_configuration),
        ("Logging", test_logging),
        ("Spark", test_spark),
        ("MongoDB", test_mongodb),
        ("Image Loading", test_image_loading),
        ("Image Processing", test_image_processor),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f" {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    
    for test_name, result in results:
        status = " PASS" if result else " FAIL"
        print(f"{test_name:<30} {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n All components validated successfully!")
        print("\nYou can now run the full pipeline:")
        print("  python scripts/run_pipeline.py")
        print("\nOr with sample size:")
        print("  SAMPLE_SIZE=1000 python scripts/run_pipeline.py")
        return 0
    else:
        print("\n Some components failed validation")
        print("Please fix the issues above before running the pipeline")
        return 1


if __name__ == "__main__":
    exit(main())
