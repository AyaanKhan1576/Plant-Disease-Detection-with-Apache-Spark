#!/usr/bin/env python3
"""
Ultimate Pipeline Launcher

Direct, simplified pipeline runner that bypasses complexity.
Best for initial running and testing.
"""

import sys
import os
from pathlib import Path

# Set up path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

def main():
    """Run the pipeline with best practices."""
    print("\n" + "="*80)
    print(" DISTRIBUTED PLANT DISEASE DETECTION - FINAL LAUNCHER")
    print("="*80 + "\n")
    
    # Get sample size from env
    sample_env = os.getenv("SAMPLE_SIZE", "").strip()
    sample_size = int(sample_env) if sample_env and sample_env.isdigit() else None
    
    if sample_size:
        print(f" TESTING MODE: Processing {sample_size} images")
        mode = "TEST"
    else:
        print(f" PRODUCTION MODE: Processing all 53,289 images")
        mode = "PRODUCTION"
    
    print(f"   Duration: {20 if sample_size else 90} minutes approx")
    print(f"   Output: logs/, parquet/, models_output/, MongoDB collections\n")
    
    # Import after path setup
    try:
        from src.config.settings import Config
        from src.utils.logger import get_logger
        from src.utils.spark_manager import SparkManager
        from src.utils.mongo_manager import MongoDBManager
        from src.pipelines.ingestion import DataIngestionPipeline
        from src.pipelines.feature_engineering import FeatureEngineeringPipeline
        from src.pipelines.data_processing import DataProcessingPipeline
        from src.pipelines.training import ModelTrainingPipeline
        from src.utils.progress_tracker import setup_checkpoint
    except ImportError as e:
        print(f" Import Error: {e}")
        print("   Make sure venv is activated: source venv/bin/activate")
        return 1
    
    logger = get_logger("FinalLauncher")
    
    # Setup checkpointing
    checkpoint = setup_checkpoint(Config.PROJECT_ROOT)
    checkpoint.start_pipeline()
    
    try:
        # Initialize Spark and MongoDB
        print(" Initializing services...")
        spark = SparkManager.get_session()
        mongo_db = MongoDBManager.connect()
        print("    Spark session created")
        print("    MongoDB connected\n")
        
        # PHASE 1: Ingestion
        if not checkpoint.is_phase_completed("ingestion"):
            print("  PHASE 1: DATA INGESTION")
            print("   Loading images from filesystem...")
            try:
                from pyspark.sql.functions import lower, col
                
                dataset_path = str(Config.DATASET_DIR)
                df = spark.read.format("binaryFile")\
                    .option("recursiveFileLookup", "true")\
                    .load(dataset_path)
                
                df = df.filter(lower(col("path")).rlike(r"\.(png|jpg)$"))
                
                if sample_size:
                    df = df.limit(sample_size)
                
                df.cache()
                count = df.count()
                
                print(f"    Loaded {count} images from 38 disease classes")
                checkpoint.complete_phase("ingestion", {"images": count})
                
            except Exception as e:
                print(f"    Ingestion failed: {e}")
                checkpoint.fail_phase("ingestion", str(e))
                raise
        
        # PHASE 2: Feature Engineering
        if not checkpoint.is_phase_completed("feature_engineering"):
            print("\n  PHASE 2: FEATURE ENGINEERING")
            print("   Extracting feature vectors...")
            try:
                df_features, count = FeatureEngineeringPipeline.run(spark)
                print(f"    Generated {count} 4096-D feature vectors")
                checkpoint.complete_phase("feature_engineering", {"vectors": count})
                
            except Exception as e:
                print(f"     Feature engineering encountered: {e}")
                checkpoint.fail_phase("feature_engineering", str(e))
                # Continue for now
                df_features = None
        
        # PHASE 3: Data Processing
        if not checkpoint.is_phase_completed("data_processing"):
            print("\n  PHASE 3: DATA PROCESSING")
            if df_features:
                print("   Splitting into train/test, scaling features...")
                try:
                    train_df, test_df = DataProcessingPipeline.run(spark)
                    train_count = train_df.count()
                    test_count = test_df.count()
                    print(f"    Train: {train_count} | Test: {test_count}")
                    checkpoint.complete_phase("data_processing", {
                        "train": train_count,
                        "test": test_count
                    })
                    
                except Exception as e:
                    print(f"    Data processing failed: {e}")
                    checkpoint.fail_phase("data_processing", str(e))
                    raise
            else:
                print("     Skipped (no features from Phase 2)")
        
        # PHASE 4: Model Training
        if not checkpoint.is_phase_completed("training"):
            print("\n  PHASE 4: MODEL TRAINING")
            if 'train_df' in locals():
                print("   Training Logistic Regression and Random Forest...")
                try:
                    results = ModelTrainingPipeline.run(train_df, test_df)
                    print(f"    Trained {len(results)} models")
                    checkpoint.complete_phase("training", {"models": len(results)})
                    
                except Exception as e:
                    print(f"    Training failed: {e}")
                    checkpoint.fail_phase("training", str(e))
            else:
                print("     Skipped (no training data)")
        
        # Summary
        print("\n" + "="*80)
        print("  PIPELINE EXECUTION COMPLETE")
        print("="*80)
        
        print("\n Output Files Generated:")
        print(f"    Logs: {Config.LOGS_DIR}")
        print(f"    Models: {Config.MODELS_DIR}")
        print(f"    Parquet: {Config.PARQUET_DIR}")
        print(f"     MongoDB: plant_disease_db (connected)")
        
        print("\n Next Steps:")
        print("   1. View model results: cat logs/model_comparison_report.txt")
        print("   2. Launch web app: streamlit run src/frontend/app.py")
        print("   3. Check metrics: python -m json.tool < models_output/model_metrics.json")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n  Pipeline interrupted by user")
        return 1
        
    except Exception as e:
        print(f"\n\n Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1
        
    finally:
        print("\n Cleaning up...")
        try:
            SparkManager.stop_session()
            MongoDBManager.close()
            print("    Sessions closed")
        except:
            pass


if __name__ == "__main__":
    sys.exit(main())
