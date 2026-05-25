#!/usr/bin/env python3
"""
Phase 2: Feature Engineering

Converts preprocessed images into numerical feature vectors.

Usage:
    python scripts/run_feature_engineering.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.settings import Config
from src.utils.logger import get_logger
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager
from src.pipelines.feature_engineering import FeatureEngineeringPipeline


logger = get_logger("FeatureEngineeringScript")


def main():
    """Run feature engineering phase."""
    try:
        Config.print_config()

        spark = SparkManager.get_session()
        MongoDBManager.connect()

        logger.info("Starting Feature Engineering Phase...")
        df_features, count = FeatureEngineeringPipeline.run(spark)

        logger.info(f"Feature Engineering Complete: {count} samples processed")
        return 0

    except Exception as e:
        logger.error(f"Feature Engineering failed: {str(e)}")
        return 1
    finally:
        SparkManager.stop_session()
        MongoDBManager.close()


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
