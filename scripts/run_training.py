#!/usr/bin/env python3
"""
Phase 3 & 4: Data Processing and Model Training

Loads processed features and trains models.

Usage:
    python scripts/run_training.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import Config
from src.utils.logger import get_logger
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager
from src.pipelines.data_processing import DataProcessingPipeline
from src.pipelines.training import ModelTrainingPipeline


logger = get_logger("TrainingScript")


def main():
    """Run data processing and model training phases."""
    try:
        Config.print_config()

        spark = SparkManager.get_session()
        MongoDBManager.connect()

        logger.info("Starting Data Processing Phase...")
        train_df, test_df = DataProcessingPipeline.run(spark)

        logger.info(f"Data Processing Complete")
        logger.info(f"  Training samples: {train_df.count()}")
        logger.info(f"  Testing samples: {test_df.count()}")

        logger.info("\nStarting Model Training Phase...")
        models_results = ModelTrainingPipeline.run(train_df, test_df)

        logger.info(f"Model Training Complete: {len(models_results)} models trained")
        return 0

    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        return 1
    finally:
        SparkManager.stop_session()
        MongoDBManager.close()


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
