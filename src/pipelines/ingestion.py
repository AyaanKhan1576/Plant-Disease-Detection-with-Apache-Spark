"""
Phase 1: Data Ingestion Pipeline

Loads images from disk using Spark and stores metadata in MongoDB.

Steps:
1. Load images using Spark binaryFile format
2. Extract metadata (path, label, dimensions)
3. Store structured records in MongoDB
4. Save processed metadata to Parquet
"""

import os
from pathlib import Path
from typing import Tuple, List, Dict, Any
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, lit, input_file_name
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

from src.config.settings import Config
from src.utils.logger import get_logger, LoggerSetup
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager
from src.utils.image_processor import ImageProcessor


logger = get_logger("DataIngestionPipeline")


class DataIngestionPipeline:
    """Handles data ingestion from disk to MongoDB and Parquet."""

    @staticmethod
    def get_class_labels() -> Dict[str, str]:
        """
        Extract class labels from dataset directory structure.

        Returns:
            Dict[str, str]: Mapping of folder names to class labels.

        Raises:
            ValueError: If dataset structure is invalid.
        """
        if not Config.DATASET_DIR.exists():
            raise ValueError(f"Dataset directory not found: {Config.DATASET_DIR}")

        labels = {}
        for class_dir in Config.DATASET_DIR.iterdir():
            if class_dir.is_dir():
                # Use folder name as class label
                labels[str(class_dir)] = class_dir.name

        if not labels:
            raise ValueError(f"No class directories found in {Config.DATASET_DIR}")

        logger.info(f"Found {len(labels)} disease classes")
        for _, label in sorted(labels.items()):
            logger.info(f"  - {label}")

        return labels

    @staticmethod
    def load_images_with_spark(spark: SparkSession) -> DataFrame:
        """
        Load images using Spark binaryFile format.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            DataFrame: DataFrame with binary image content.

        Raises:
            ValueError: If no images found.
        """
        try:
            logger.info(f"Loading images from {Config.DATASET_DIR}")

            # Read binary files recursively - support both PNG and JPG
            dataset_path = str(Config.DATASET_DIR)
            # Use wildcard to match all image files
            df_images = spark.read.format("binaryFile").option("recursiveFileLookup", "true").load(
                dataset_path
            )
            
            # Filter for PNG and JPG files only
            from pyspark.sql.functions import lower
            df_images = df_images.filter(
                lower(col("path")).rlike(r"\.(png|jpg)$")
            )

            if df_images.count() == 0:
                raise ValueError("No PNG/JPG images found in dataset directory")
            
            # Apply sampling if configured
            if Config.SAMPLE_SIZE:
                logger.info(f"Sampling {Config.SAMPLE_SIZE} images for testing")
                df_images = df_images.limit(Config.SAMPLE_SIZE)

            logger.info(f"Loaded {df_images.count()} images")
            df_images.show(truncate=False, n=3)

            return df_images

        except Exception as e:
            logger.error(f"Failed to load images: {str(e)}")
            raise

    @staticmethod
    def extract_metadata(df_images: DataFrame) -> DataFrame:
        """
        Extract metadata from loaded images.

        Adds columns:
        - path: File path
        - label: Class label derived from parent directory
        - file_size: File size in bytes
        - file_name: Just the filename

        Args:
            df_images (DataFrame): Raw image DataFrame.

        Returns:
            DataFrame: DataFrame with metadata columns.
        """
        logger.info("Extracting metadata from images...")

        try:
            # Extract file path
            df = df_images.withColumn("path", col("path"))

            # Extract label from path (folder name before filename)
            # Path format: /path/to/dataset/ClassName/image.jpg
            df = df.withColumn(
                "label",
                input_file_name().substr(
                    len(str(Config.DATASET_DIR)) + 2,
                    255,
                ),
            ).withColumn("label", input_file_name())

            # Extract label from path components
            df = df.withColumn(
                "label",
                df["path"].substr(
                    df["path"].rlike("[^/]*$") * 0 + len(str(Config.DATASET_DIR)) + 2,
                    255,
                ),
            )

            # Use modular arithmetic to extract class from path
            dataset_str = str(Config.DATASET_DIR)
            df = df.withColumn(
                "path_suffix",
                df["path"].substr(len(dataset_str) + 2, 255),
            )

            # Extract label (folder name)
            from pyspark.sql.functions import regexp_extract

            df = df.withColumn(
                "label",
                regexp_extract(col("path_suffix"), r"^([^/]+)/", 1),
            )

            df = df.withColumn(
                "file_size", (col("modificationTime") - col("modificationTime")) + col("content").cast("binary").cast("string")
            )

            # Get file size differently
            df = df.drop("path_suffix")
            df = df.withColumn("file_size", 0)  # Will be set later

            logger.info("Metadata extraction complete")
            df.show(truncate=False, n=3)

            return df

        except Exception as e:
            logger.error(f"Failed to extract metadata: {str(e)}")
            raise

    @staticmethod
    def extract_image_dimensions(df: DataFrame) -> DataFrame:
        """
        Extract image dimensions using a UDF.

        Args:
            df (DataFrame): DataFrame with image content.

        Returns:
            DataFrame: DataFrame with added width and height columns.
        """
        logger.info("Extracting image dimensions...")

        from pyspark.sql.functions import udf
        from pyspark.sql.types import IntegerType
        from PIL import Image
        from io import BytesIO

        def get_dimensions(image_bytes):
            """Extract image dimensions from binary content."""
            try:
                if image_bytes is None:
                    return None, None
                image = Image.open(BytesIO(image_bytes))
                return int(image.width), int(image.height)
            except Exception:
                return None, None

        # Create UDF
        dimension_udf = udf(
            lambda x: get_dimensions(x),
            "struct<width:int,height:int>"
        )

        try:
            df = df.withColumn("dimensions", dimension_udf(col("content")))
            df = df.withColumn("width", col("dimensions.width"))
            df = df.withColumn("height", col("dimensions.height"))
            df = df.drop("dimensions")

            logger.info("Image dimensions extracted successfully")
            return df

        except Exception as e:
            logger.error(f"Failed to extract dimensions: {str(e)}")
            # Return without dimensions if extraction fails
            return df.withColumn("width", lit(None).cast(IntegerType())) \
                     .withColumn("height", lit(None).cast(IntegerType()))

    @staticmethod
    def prepare_metadata_dataframe(df_images: DataFrame) -> DataFrame:
        """
        Prepare clean metadata DataFrame from raw images.

        Args:
            df_images (DataFrame): Raw image DataFrame.

        Returns:
            DataFrame: Clean metadata DataFrame.
        """
        logger.info("Preparing metadata DataFrame...")

        try:
            from pyspark.sql.functions import regexp_extract, length

            # Extract label from path
            # Path format: /path/to/plantvillage_no_background/ClassName/image.jpg
            dataset_pattern = str(Config.DATASET_DIR).replace("\\", "/")
            df = df_images.withColumn(
                "path_clean", col("path")
            ).withColumn(
                "label",
                regexp_extract(col("path"), r"plantvillage_no_background/([^/]+)/", 1),
            ).withColumn(
                "file_name",
                regexp_extract(col("path"), r"([^/]+\.jpg)$", 1),
            ).withColumn(
                "file_size", length(col("content"))
            )

            # Select relevant columns
            df = df.select(
                "path",
                "label",
                "file_name",
                "file_size",
            )

            logger.info("Metadata preparation complete")
            df.show(truncate=False, n=5)

            return df

        except Exception as e:
            logger.error(f"Error preparing metadata: {str(e)}")
            raise

    @staticmethod
    def store_metadata_mongodb(df_metadata: DataFrame) -> int:
        """
        Store metadata in MongoDB.

        Args:
            df_metadata (DataFrame): Metadata DataFrame.

        Returns:
            int: Number of records inserted.
        """
        logger.info("Storing metadata in MongoDB...")

        try:
            # Convert to list of dictionaries
            records = [row.asDict() for row in df_metadata.collect()]

            # Add insertion timestamp
            from datetime import datetime
            timestamp = datetime.utcnow()
            for record in records:
                record["inserted_at"] = timestamp

            # Insert into MongoDB
            if records:
                inserted_ids = MongoDBManager.insert_many(
                    Config.MONGO_COLLECTION_IMAGES,
                    records,
                    ordered=False,
                )
                logger.info(f"Inserted {len(inserted_ids)} records into MongoDB")
                return len(inserted_ids)
            else:
                logger.warning("No records to insert")
                return 0

        except Exception as e:
            logger.error(f"Failed to store metadata in MongoDB: {str(e)}")
            raise

    @staticmethod
    def save_metadata_parquet(df_metadata: DataFrame) -> str:
        """
        Save metadata to Parquet format.

        Args:
            df_metadata (DataFrame): Metadata DataFrame.

        Returns:
            str: Path to saved Parquet file.
        """
        logger.info("Saving metadata to Parquet...")

        try:
            output_path = Config.PARQUET_DIR / "images_metadata"
            output_path_str = str(output_path)

            # Overwrite if exists
            df_metadata.write.mode("overwrite").parquet(output_path_str)

            logger.info(f"Saved metadata to {output_path_str}")
            return output_path_str

        except Exception as e:
            logger.error(f"Failed to save metadata to Parquet: {str(e)}")
            raise

    @staticmethod
    def run(spark: SparkSession) -> Tuple[DataFrame, int]:
        """
        Execute complete data ingestion pipeline.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            Tuple[DataFrame, int]: (metadata_DataFrame, record_count)
        """
        logger.info("=" * 60)
        logger.info("PHASE 1: DATA INGESTION")
        logger.info("=" * 60)

        timer_key = "ingestion"
        LoggerSetup.start_timer(timer_key)

        try:
            # Validate dataset
            Config.validate_dataset()

            # Load images
            df_images = DataIngestionPipeline.load_images_with_spark(spark)

            # Prepare metadata
            df_metadata = DataIngestionPipeline.prepare_metadata_dataframe(df_images)

            # Cache metadata for multiple operations
            SparkManager.cache_dataframe(df_metadata)

            # Store in MongoDB
            record_count = DataIngestionPipeline.store_metadata_mongodb(df_metadata)

            # Save to Parquet
            DataIngestionPipeline.save_metadata_parquet(df_metadata)

            elapsed = LoggerSetup.end_timer(
                timer_key, logger, "Data Ingestion Phase"
            )

            logger.info(f"Successfully ingested {record_count} image records")
            logger.info("=" * 60)

            return df_metadata, record_count

        except Exception as e:
            logger.error(f"Data ingestion pipeline failed: {str(e)}")
            raise


if __name__ == "__main__":
    spark = SparkManager.get_session()
    try:
        df_metadata, count = DataIngestionPipeline.run(spark)
        logger.info(f"Ingestion complete: {count} records")
    finally:
        SparkManager.stop_session()
