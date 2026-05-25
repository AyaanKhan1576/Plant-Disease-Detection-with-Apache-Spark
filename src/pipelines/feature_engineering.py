"""
Phase 2: Feature Engineering Pipeline

Transforms raw images into numerical feature vectors.

Steps:
1. Load images using binaryFile format
2. Convert to grayscale
3. Resize to fixed dimensions
4. Flatten to vectors
5. Normalize pixel values
6. Store feature vectors in MongoDB and Parquet
"""

from typing import Tuple
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import udf, col
from pyspark.sql.types import ArrayType, FloatType
import numpy as np
from io import BytesIO
from PIL import Image

from src.config.settings import Config
from src.utils.logger import get_logger, LoggerSetup
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager


logger = get_logger("FeatureEngineeringPipeline")


def _extract_features_impl(image_bytes, image_path):
    """
    Standalone function for feature extraction (needs to be at module level for serialization).
    
    Args:
        image_bytes: Binary image data
        image_path: Path to image
        
    Returns:
        List of float features or None
    """
    try:
        if image_bytes is None:
            return None

        image = Image.open(BytesIO(image_bytes))
        if image.mode != "L":
            image = image.convert("L")

        size = 64  # Fixed since we can't access Config in serialized context
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BILINEAR)

        array = np.array(image, dtype=np.float32)
        features = array.flatten()

        # Normalize to [0, 1]
        min_val = np.min(features)
        max_val = np.max(features)
        if max_val - min_val > 0:
            features = (features - min_val) / (max_val - min_val)
        else:
            features = np.zeros_like(features)

        return features.tolist()
    except:
        return None


class FeatureEngineeringPipeline:
    """Handles image feature engineering and vectorization."""

    @staticmethod
    def extract_features_udf():
        """Create a UDF for feature extraction from image binary content."""
        # Use module-level function for better serialization
        return udf(_extract_features_impl, ArrayType(FloatType()))

    @staticmethod
    def extract_label_from_path(image_path: str) -> str:
        """
        Extract disease class label from image path.

        Path format: /path/to/plantvillage_no_background/ClassName/image.jpg

        Args:
            image_path (str): Full path to image.

        Returns:
            str: Disease class label.
        """
        try:
            # Split path and find class folder
            parts = image_path.split("/")
            for i, part in enumerate(parts):
                if part == "plantvillage_no_background" and i + 1 < len(parts):
                    return parts[i + 1]
            return "unknown"
        except Exception:
            return "unknown"

    @staticmethod
    def load_images_and_extract_features(spark: SparkSession) -> DataFrame:
        """
        Load images and extract features in distributed manner.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            DataFrame: DataFrame with image paths, labels, and feature vectors.
        """
        logger.info("Loading images and extracting features...")

        try:
            # Read binary files recursively
            dataset_path = str(Config.DATASET_DIR)
            df_images = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(
                dataset_path
            )
            
            # Filter for PNG and JPG files only
            from pyspark.sql.functions import lower
            df_images = df_images.filter(
                lower(col("path")).rlike(r"\.(png|jpg)$")
            )

            # Apply sampling before count to avoid full-dataset scan during test runs.
            if Config.SAMPLE_SIZE:
                logger.info(f"Sampling {Config.SAMPLE_SIZE} images for testing")
                df_images = df_images.limit(Config.SAMPLE_SIZE)

            image_count = df_images.count()
            if image_count == 0:
                raise ValueError("No PNG/JPG images found in dataset directory")

            logger.info(f"Loaded {image_count} images")

            # Extract features using UDF
            feature_extraction_udf = FeatureEngineeringPipeline.extract_features_udf()

            from pyspark.sql.functions import regexp_extract

            df_features = df_images.withColumn(
                "label",
                regexp_extract(col("path"), r"plantvillage_no_background/([^/]+)/", 1),
            ).withColumn(
                "file_name",
                regexp_extract(col("path"), r"([^/]+\.(jpg|png))$", 1),
            ).withColumn(
                "features",
                feature_extraction_udf(col("content"), col("path")),
            ).filter(
                col("features").isNotNull()
            ).select(
                "path",
                "label",
                "file_name",
                "features",
            )

            logger.info(f"Extracted features from {df_features.count()} images")
            logger.info("Feature extraction complete; skipping row preview in logs")

            return df_features

        except Exception as e:
            logger.error(f"Failed to extract features: {str(e)}")
            raise

    @staticmethod
    def store_features_mongodb(df_features: DataFrame) -> int:
        """
        Store feature vectors in MongoDB.

        Args:
            df_features (DataFrame): DataFrame with features.

        Returns:
            int: Number of features stored.
        """
        logger.info("Storing features in MongoDB...")

        try:
            # Clear previous feature vectors for deterministic fresh writes in this phase.
            MongoDBManager.delete_many(Config.MONGO_COLLECTION_FEATURES, {})

            batch_size = 500
            batch = []
            total_inserted = 0

            # Stream rows from Spark to driver in partition-sized chunks.
            # This avoids collect() OOM and avoids foreachPartition serialization issues.
            for row in df_features.toLocalIterator():
                features = row.features
                record = {
                    "path": row.path,
                    "label": row.label,
                    "file_name": row.file_name,
                    "features": features,
                    "feature_size": len(features) if features else 0,
                }
                batch.append(record)

                if len(batch) >= batch_size:
                    inserted_ids = MongoDBManager.insert_many(
                        Config.MONGO_COLLECTION_FEATURES,
                        batch,
                        ordered=False,
                    )
                    total_inserted += len(inserted_ids)
                    batch.clear()

            if batch:
                inserted_ids = MongoDBManager.insert_many(
                    Config.MONGO_COLLECTION_FEATURES,
                    batch,
                    ordered=False,
                )
                total_inserted += len(inserted_ids)

            logger.info(f"Stored {total_inserted} feature vectors in MongoDB")
            return total_inserted

        except Exception as e:
            logger.error(f"Failed to store features in MongoDB: {str(e)}")
            raise

    @staticmethod
    def save_features_parquet(df_features: DataFrame) -> str:
        """
        Save feature vectors to Parquet format.

        Args:
            df_features (DataFrame): DataFrame with features.

        Returns:
            str: Path to saved Parquet file.
        """
        logger.info("Saving features to Parquet...")

        try:
            output_path = Config.PARQUET_DIR / "feature_vectors"
            output_path_str = str(output_path)

            df_features.write.mode("overwrite").parquet(output_path_str)

            logger.info(f"Saved features to {output_path_str}")
            return output_path_str

        except Exception as e:
            logger.error(f"Failed to save features to Parquet: {str(e)}")
            raise

    @staticmethod
    def log_class_distribution(df_features: DataFrame) -> None:
        """
        Log the distribution of classes.

        Args:
            df_features (DataFrame): DataFrame with features.
        """
        try:
            from pyspark.sql.functions import count

            dist = df_features.groupBy("label").agg(count("*").alias("count")) \
                              .orderBy(col("count").desc())

            logger.info("Class distribution in features:")
            for row in dist.collect():
                logger.info(f"  {row.label}: {row['count']} samples")

        except Exception as e:
            logger.warning(f"Could not log class distribution: {str(e)}")

    @staticmethod
    def run(spark: SparkSession) -> Tuple[DataFrame, int]:
        """
        Execute complete feature engineering pipeline.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            Tuple[DataFrame, int]: (features_DataFrame, feature_count)
        """
        logger.info("=" * 60)
        logger.info("PHASE 2: FEATURE ENGINEERING")
        logger.info("=" * 60)

        timer_key = "feature_engineering"
        LoggerSetup.start_timer(timer_key)

        try:
            # Load images and extract features
            df_features = FeatureEngineeringPipeline.load_images_and_extract_features(spark)

            # Cache for multiple operations
            SparkManager.cache_dataframe(df_features)

            # Log class distribution
            FeatureEngineeringPipeline.log_class_distribution(df_features)

            # Store in MongoDB
            feature_count = FeatureEngineeringPipeline.store_features_mongodb(df_features)

            # Save to Parquet
            FeatureEngineeringPipeline.save_features_parquet(df_features)

            elapsed = LoggerSetup.end_timer(
                timer_key, logger, "Feature Engineering Phase"
            )

            logger.info(f"Successfully engineered {feature_count} feature vectors")
            logger.info("=" * 60)

            return df_features, feature_count

        except Exception as e:
            logger.error(f"Feature engineering pipeline failed: {str(e)}")
            raise


if __name__ == "__main__":
    spark = SparkManager.get_session()
    try:
        df_features, count = FeatureEngineeringPipeline.run(spark)
        logger.info(f"Feature engineering complete: {count} samples")
    finally:
        SparkManager.stop_session()
