"""
Configuration module for distributed plant disease detection pipeline.

This module provides centralized configuration for all pipeline components:
- Spark settings
- MongoDB connection
- Feature engineering parameters
- Model training settings
- Data paths
"""

import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Centralized configuration for the entire pipeline."""

    # ============== PROJECT PATHS ==============
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    DATASET_DIR = DATA_DIR / "plantvillage_no_background"
    PARQUET_DIR = PROJECT_ROOT / "parquet"
    MODELS_DIR = PROJECT_ROOT / "models_output"
    LOGS_DIR = PROJECT_ROOT / "logs"

    # Ensure directories exist
    for directory in [PARQUET_DIR, MODELS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # ============== SPARK SETTINGS ==============
    SPARK_APP_NAME = "PlantDiseaseDetection"
    SPARK_MASTER = "local[*]"  # Use all available cores
    SPARK_MEMORY = "4g"
    SPARK_EXECUTOR_MEMORY = "4g"
    SPARK_DRIVER_MEMORY = "4g"
    SPARK_SHUFFLE_PARTITIONS = 100
    SPARK_DEFAULT_PARALLELISM = 200

    # Advanced Spark settings for performance
    SPARK_SETTINGS = {
        "spark.app.name": SPARK_APP_NAME,
        "spark.master": SPARK_MASTER,
        "spark.driver.memory": SPARK_DRIVER_MEMORY,
        "spark.executor.memory": SPARK_EXECUTOR_MEMORY,
        "spark.sql.shuffle.partitions": SPARK_SHUFFLE_PARTITIONS,
        "spark.default.parallelism": SPARK_DEFAULT_PARALLELISM,
        "spark.sql.parquet.compression.codec": "snappy",
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.adaptive.skewJoin.enabled": "true",
        "spark.sql.adaptive.maxShuffledHashJoinLocalMapperNum": "64",
    }

    # ============== MONGODB SETTINGS ==============
    MONGO_URI = "mongodb://localhost:27017"
    MONGO_DB_NAME = "plant_disease_db"
    MONGO_COLLECTION_IMAGES = "images_metadata"
    MONGO_COLLECTION_FEATURES = "feature_vectors"
    MONGO_COLLECTION_MODELS = "model_metadata"

    # MongoDB connection settings
    MONGO_CONNECTION_TIMEOUT = 5000  # milliseconds
    MONGO_SOCKET_TIMEOUT = 30000  # milliseconds

    # ============== IMAGE PROCESSING ==============
    IMAGE_SIZE = 64  # Resize to 64x64 pixels
    IMAGE_CHANNELS = 1  # Grayscale (1 channel)
    FEATURE_VECTOR_SIZE = IMAGE_SIZE * IMAGE_SIZE  # 4096 for 64x64

    # ============== DATA PROCESSING ==============
    TRAIN_TEST_SPLIT = 0.8  # 80% training, 20% testing
    RANDOM_SEED = 42  # For reproducibility
    CLASS_IMBALANCE_HANDLING = True  # Handle imbalanced classes
    NORMALIZE_FEATURES = True  # Normalize pixel values to [0,1]

    # ============== SAMPLING ==============
    # Set to None for full dataset, or a number to limit images (e.g., 1000 for testing)
    SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "0")) or None
    # If SAMPLE_SIZE is set, limit to this many images for faster testing

    # ============== MODEL TRAINING ==============
    # Logistic Regression parameters
    LOGISTIC_REGRESSION_PARAMS = {
        "maxIter": 100,
        "regParam": 0.01,
        "elasticNetParam": 0.0,  # Pure L2 regularization
        "threshold": 0.5,
    }

    # Random Forest parameters
    RANDOM_FOREST_PARAMS = {
        "numTrees": 25,
        "maxDepth": 10,
        "maxBins": 16,
        "minInstancesPerNode": 2,
        "subsamplingRate": 0.7,
        "featureSubsetStrategy": "sqrt",
        "seed": RANDOM_SEED,
    }

    # ============== LOGGING SETTINGS ==============
    LOG_LEVEL = "INFO"
    LOG_FORMAT = (
        "%(asctime)s - %(name)s - %(levelname)s - "
        "[%(filename)s:%(lineno)d] - %(message)s"
    )
    LOG_FILE_FORMAT = LOG_FORMAT

    # ============== PARTITIONING STRATEGY ==============
    # Experiment with different partition counts
    PARTITION_COUNTS = [50, 100, 200]  # For performance analysis
    DEFAULT_PARTITION_COUNT = 100

    # ============== CACHE SETTINGS ==============
    CACHE_ENABLED = True
    CACHE_STORAGE_LEVEL = "MEMORY_AND_DISK"  # Use disk if memory is full

    # ============== PERFORMANCE MONITORING ==============
    MONITOR_RUNTIME = True
    SAVE_RUNTIME_METRICS = True
    METRICS_FILE = LOGS_DIR / "runtime_metrics.txt"

    @classmethod
    def get_spark_configs(cls) -> Dict[str, str]:
        """
        Get Spark configuration dictionary.

        Returns:
            Dict[str, str]: Spark configuration key-value pairs.
        """
        return cls.SPARK_SETTINGS

    @classmethod
    def get_mongo_settings(cls) -> Dict[str, Any]:
        """
        Get MongoDB connection settings.

        Returns:
            Dict[str, Any]: MongoDB connection parameters.
        """
        return {
            "uri": cls.MONGO_URI,
            "db_name": cls.MONGO_DB_NAME,
            "collection_images": cls.MONGO_COLLECTION_IMAGES,
            "collection_features": cls.MONGO_COLLECTION_FEATURES,
            "connection_timeout": cls.MONGO_CONNECTION_TIMEOUT,
            "socket_timeout": cls.MONGO_SOCKET_TIMEOUT,
        }

    @classmethod
    def validate_dataset(cls) -> bool:
        """
        Validate that the dataset directory exists and contains data.

        Returns:
            bool: True if dataset is valid, False otherwise.

        Raises:
            ValueError: If dataset is missing or invalid.
        """
        if not cls.DATASET_DIR.exists():
            raise ValueError(
                f"Dataset directory not found: {cls.DATASET_DIR}"
            )

        # Check if any subdirectories exist (disease classes)
        subdirs = list(cls.DATASET_DIR.glob("*/"))
        if not subdirs:
            raise ValueError(
                f"No disease classes found in {cls.DATASET_DIR}"
            )

        return True

    @classmethod
    def print_config(cls) -> None:
        """Print current configuration for debugging."""
        print("\n" + "=" * 60)
        print("PIPELINE CONFIGURATION")
        print("=" * 60)
        print(f"Project Root: {cls.PROJECT_ROOT}")
        print(f"Dataset: {cls.DATASET_DIR}")
        print(f"Parquet Output: {cls.PARQUET_DIR}")
        print(f"Models Output: {cls.MODELS_DIR}")
        print(f"\nSpark Master: {cls.SPARK_MASTER}")
        print(f"Spark Driver Memory: {cls.SPARK_DRIVER_MEMORY}")
        print(f"Shuffle Partitions: {cls.SPARK_SHUFFLE_PARTITIONS}")
        print(f"\nMongoDB: {cls.MONGO_URI}")
        print(f"Database: {cls.MONGO_DB_NAME}")
        print(f"\nImage Size: {cls.IMAGE_SIZE}x{cls.IMAGE_SIZE}")
        print(f"Feature Vector Size: {cls.FEATURE_VECTOR_SIZE}")
        print(f"Train/Test Split: {cls.TRAIN_TEST_SPLIT}")
        print(f"\nRandom Seed: {cls.RANDOM_SEED}")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    Config.validate_dataset()
    Config.print_config()
