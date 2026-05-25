#!/usr/bin/env python3
"""Simple pipeline test with better error handling"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

# Set sample size for testing
os.environ['SAMPLE_SIZE'] = '100'

from src.config.settings import Config
from src.utils.logger import get_logger
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager
from src.utils.progress_tracker import setup_checkpoint

logger = get_logger("TestPipeline")

print("\n" + "="*80)
print("SIMPLE PIPELINE TEST - 100 IMAGES")
print("="*80 + "\n")

try:
    # Initialize
    print("Step 1: Initialize Spark...")
    spark = SparkManager.get_session()
    print(f" Spark {spark.version} ready\n")
    
    print("Step 2: Initialize MongoDB...")
    mongo = MongoDBManager.connect()
    print(" MongoDB ready\n")
    
    print("Step 3: Phase 1 - Data Ingestion...")
    from pyspark.sql.functions import lower, col
    
    dataset_path = str(Config.DATASET_DIR)
    print(f"   Loading from: {dataset_path}")
    
    df = spark.read.format("binaryFile")\
        .option("recursiveFileLookup", "true")\
        .load(dataset_path)
    
    print(f"   Found {df.count()} total files")
    
    df = df.filter(lower(col("path")).rlike(r"\.(png|jpg)$"))
    df = df.limit(100)
    df.cache()
    
    count = df.count()
    print(f" Loaded {count} images\n")
    
    # Show sample
    df.select("path").limit(3).show()
    print()
    
    print("Step 4: Phase 2 - Feature Extraction...")
    from src.pipelines.feature_engineering import FeatureEngineeringPipeline
    
    df_features = FeatureEngineeringPipeline.load_images_and_extract_features(spark)
    df_features.cache()
    feature_count = df_features.count()
    
    print(f" Extracted {feature_count} feature vectors\n")
    
    # Show sample features
    df_features.select("path", "label").limit(3).show()
    
    print("\n PIPELINE COMPLETED SUCCESSFULLY")
    
except Exception as e:
    print(f"\n ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
finally:
    print("\nCleaning up...")
    SparkManager.stop_session()
    print(" Done")
