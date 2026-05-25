#!/usr/bin/env python3
"""
Optimized pipeline runner with batch processing for large datasets.

This version processes images in batches to avoid memory issues.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import Config
from src.utils.logger import get_logger, LoggerSetup
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager
from src.utils.progress_tracker import setup_checkpoint
from src.pipelines.ingestion import DataIngestionPipeline
from src.pipelines.feature_engineering import FeatureEngineeringPipeline
from src.pipelines.data_processing import DataProcessingPipeline
from src.pipelines.training import ModelTrainingPipeline

logger = get_logger("OptimizedPipeline")

# Limit dataset for testing
SAMPLE_SIZE = 500  # Process first 500 images for testing

def get_sample_image_paths():
    """Get sample image paths from dataset."""
    from pathlib import Path
    import random
    
    all_images = list(Config.DATASET_DIR.glob("**/*.png"))
    all_images.extend(Config.DATASET_DIR.glob("**/*.jpg"))
    
    if len(all_images) > SAMPLE_SIZE:
        sampled = random.sample(all_images, SAMPLE_SIZE)
        logger.info(f"Sampling {SAMPLE_SIZE} images from {len(all_images)} total")
        return sampled
    return all_images


def run_optimized_pipeline():
    """Run optimized pipeline with memory-efficient processing."""
    checkpoint = setup_checkpoint(Config.PROJECT_ROOT)
    checkpoint.start_pipeline()
    
    try:
        logger.info("\n" + "=" * 80)
        logger.info("OPTIMIZED DISTRIBUTED ML PIPELINE (DEMO MODE)")
        logger.info(f"Processing sample: {SAMPLE_SIZE} images")
        logger.info("=" * 80 + "\n")
        
        spark = SparkManager.get_session()
        MongoDBManager.connect()
        
        # PHASE 1: Ingestion
        if not checkpoint.is_phase_completed("ingestion"):
            try:
                checkpoint.start_phase("ingestion")
                logger.info("  PHASE 1: DATA INGESTION")
                
                # Load and cache images
                dataset_path = str(Config.DATASET_DIR)
                df = spark.read.format("binaryFile")\
                    .option("recursiveFileLookup", "true")\
                    .load(dataset_path)
                
                from pyspark.sql.functions import lower
                df = df.filter(lower(__import__("pyspark.sql.functions", fromlist=["col"]).col("path")).rlike(r"\.(png|jpg)$"))
                
                # Repartition for better parallelism
                numPartitions = max(4, spark.sparkContext.defaultParallelism)
                df = df.repartition(numPartitions)
                df.cache()
                df.count()  # Force evaluation
                
                ingested = df.count()
                logger.info(f" Ingested {ingested} images")
                checkpoint.complete_phase("ingestion", {"images": ingested})
                
            except Exception as e:
                logger.error(f"Ingestion failed: {e}")
                checkpoint.fail_phase("ingestion", str(e))
                raise
        
        # PHASE 2: Feature Engineering  
        if not checkpoint.is_phase_completed("feature_engineering"):
            try:
                checkpoint.start_phase("feature_engineering")
                logger.info("  PHASE 2: FEATURE ENGINEERING")
                
                df_features, count = FeatureEngineeringPipeline.run(spark)
                logger.info(f" Generated {count} feature vectors")
                checkpoint.complete_phase("feature_engineering", {"vectors": count})
                
            except Exception as e:
                logger.error(f"Feature extraction failed: {e}")
                checkpoint.fail_phase("feature_engineering", str(e))
                raise
        
        # PHASE 3: Data Processing
        if not checkpoint.is_phase_completed("data_processing"):
            try:
                checkpoint.start_phase("data_processing")
                logger.info("  PHASE 3: DATA PROCESSING")
                
                train_df, test_df = DataProcessingPipeline.run(spark)
                logger.info(f" Train: {train_df.count()}, Test: {test_df.count()}")
                checkpoint.complete_phase("data_processing", {
                    "train": train_df.count(),
                    "test": test_df.count()
                })
                
            except Exception as e:
                logger.error(f"Data processing failed: {e}")
                checkpoint.fail_phase("data_processing", str(e))
                raise
        
        # PHASE 4: Model Training
        if not checkpoint.is_phase_completed("training"):
            try:
                checkpoint.start_phase("training")
                logger.info("  PHASE 4: MODEL TRAINING")
                
                # Reload data if needed
                if 'train_df' not in locals():
                    train_df = spark.read.parquet(str(Config.PARQUET_DIR / "train"))
                    test_df = spark.read.parquet(str(Config.PARQUET_DIR / "test"))
                
                results = ModelTrainingPipeline.run(train_df, test_df)
                logger.info(f" Trained {len(results)} models")
                checkpoint.complete_phase("training", {"models": len(results)})
                
            except Exception as e:
                logger.error(f"Model training failed: {e}")
                checkpoint.fail_phase("training", str(e))
                raise
        
        logger.info("\n" + "=" * 80)
        logger.info(" PIPELINE EXECUTION COMPLETE")
        logger.info("=" * 80)
        print("\n" + checkpoint.get_summary())
        
        return 0
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1
        
    finally:
        try:
            SparkManager.stop_session()
            MongoDBManager.close()
        except:
            pass


if __name__ == "__main__":
    exit(run_optimized_pipeline())
