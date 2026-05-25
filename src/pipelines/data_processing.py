"""
Phase 3: Data Processing Pipeline

Prepares feature vectors for model training.

Steps:
1. Load feature vectors from MongoDB or Parquet
2. Analyze class distribution
3. Handle class imbalance if needed
4. Split into train/test sets
5. Apply feature scaling (normalization)
6. Cache processed data
"""

from typing import Tuple
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, count, when, udf
from pyspark.ml.feature import Normalizer, StandardScaler, VectorAssembler
from pyspark.ml import Pipeline
from pyspark.sql.types import DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT

from src.config.settings import Config
from src.utils.logger import get_logger, LoggerSetup
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager


logger = get_logger("DataProcessingPipeline")


# Module-level UDF function for array to vector conversion
# Must be at module level for Spark pickling/serialization
def _array_to_vector(array):
    """
    Convert an array of floats to a Spark ML Vector.
    
    Args:
        array: Array of float values
        
    Returns:
        Spark ML Vector or None
    """
    if array is None:
        return None
    return Vectors.dense(array)


class DataProcessingPipeline:
    """Handles data processing and preparation for model training."""

    @staticmethod
    def load_features_from_parquet(spark: SparkSession) -> DataFrame:
        """
        Load feature vectors from Parquet.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            DataFrame: Feature vectors DataFrame.
        """
        logger.info("Loading features from Parquet...")

        try:
            parquet_path = Config.PARQUET_DIR / "feature_vectors"
            parquet_path_str = str(parquet_path)

            df = spark.read.parquet(parquet_path_str)

            logger.info(f"Loaded {df.count()} feature vectors from Parquet")
            return df

        except Exception as e:
            logger.error(f"Failed to load from Parquet: {str(e)}")
            raise

    @staticmethod
    def load_features_from_mongodb(spark: SparkSession) -> DataFrame:
        """
        Load feature vectors from MongoDB.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            DataFrame: Feature vectors DataFrame.
        """
        logger.info("Loading features from MongoDB...")

        try:
            # Get records from MongoDB
            records = MongoDBManager.find_many(
                Config.MONGO_COLLECTION_FEATURES
            )

            logger.info(f"Retrieved {len(records)} records from MongoDB")

            # Convert to Spark DataFrame
            if records:
                df = spark.createDataFrame(records)
                return df
            else:
                raise ValueError("No features found in MongoDB")

        except Exception as e:
            logger.error(f"Failed to load from MongoDB: {str(e)}")
            raise

    @staticmethod
    def analyze_class_distribution(df: DataFrame) -> None:
        """
        Analyze and log class distribution.

        Args:
            df (DataFrame): DataFrame with features and labels.
        """
        logger.info("Analyzing class distribution...")

        try:
            class_dist = df.groupBy("label").agg(count("*").alias("count")) \
                          .orderBy(col("count").desc())

            logger.info("\nClass Distribution:")
            total = df.count()
            for row in class_dist.collect():
                label = row.label
                count_val = row['count']
                percentage = (count_val / total) * 100
                logger.info(f"  {label}: {count_val} ({percentage:.2f}%)")

            logger.info(f"Total samples: {total}\n")

        except Exception as e:
            logger.warning(f"Could not analyze class distribution: {str(e)}")

    @staticmethod
    def handle_class_imbalance(df: DataFrame) -> DataFrame:
        """
        Handle class imbalance using undersampling or balancing.

        Args:
            df (DataFrame): DataFrame with features and labels.

        Returns:
            DataFrame: Balanced DataFrame.
        """
        if not Config.CLASS_IMBALANCE_HANDLING:
            return df

        logger.info("Handling class imbalance...")

        try:
            # Find the minimum class count
            class_counts = df.groupBy("label").agg(count("*").alias("count"))
            min_count = class_counts.agg({"count": "min"}).collect()[0][0]

            logger.info(f"Minimum class count: {min_count}")

            # Sample each class to have equal representation
            balanced_dfs = []
            for row in class_counts.collect():
                label = row.label
                label_df = df.filter(col("label") == label)

                # Sample fraction
                fraction = min_count / label_df.count()
                sampled_df = label_df.sample(fraction=fraction, seed=Config.RANDOM_SEED)
                balanced_dfs.append(sampled_df)

            # Union all balanced dataframes
            df_balanced = balanced_dfs[0]
            for other_df in balanced_dfs[1:]:
                df_balanced = df_balanced.union(other_df)

            logger.info(f"Balanced dataset: {df_balanced.count()} samples")
            return df_balanced

        except Exception as e:
            logger.warning(f"Could not balance classes: {str(e)}")
            return df

    @staticmethod
    def split_train_test(df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """
        Split data into training and testing sets.

        Args:
            df (DataFrame): Input DataFrame.

        Returns:
            Tuple[DataFrame, DataFrame]: (train_df, test_df)
        """
        logger.info(
            f"Splitting data: {Config.TRAIN_TEST_SPLIT*100}% train, "
            f"{(1-Config.TRAIN_TEST_SPLIT)*100}% test"
        )

        try:
            train_df, test_df = df.randomSplit(
                [Config.TRAIN_TEST_SPLIT, 1 - Config.TRAIN_TEST_SPLIT],
                seed=Config.RANDOM_SEED,
            )

            logger.info(f"Training set: {train_df.count()} samples")
            logger.info(f"Testing set: {test_df.count()} samples")

            return train_df, test_df

        except Exception as e:
            logger.error(f"Failed to split train/test: {str(e)}")
            raise

    @staticmethod
    def create_feature_vector_column(df: DataFrame) -> DataFrame:
        """
        Create a Spark ML Vector column from features array.

        Converts the ArrayType(FloatType) features column into a proper 
        Spark ML Vector column that can be used with ML algorithms.

        Args:
            df (DataFrame): DataFrame with features column (array of floats).

        Returns:
            DataFrame: DataFrame with added 'feature_vector' column.
        """
        logger.info("Creating feature vector column...")

        try:
            # Create UDF using module-level function for proper serialization
            array_to_vector_udf = udf(_array_to_vector, VectorUDT())
            
            # Convert array column to vector
            df = df.withColumn("feature_vector", 
                              array_to_vector_udf(col("features")))
            
            # Drop original array column
            df = df.drop("features")

            logger.info("Feature vector column created successfully")
            return df

        except Exception as e:
            logger.error(f"Failed to create feature vector: {str(e)}")
            raise

    @staticmethod
    def scale_features(df: DataFrame) -> Tuple[DataFrame, object]:
        """
        Apply feature scaling using StandardScaler.

        Scales features to zero mean and unit variance.

        Args:
            df (DataFrame): DataFrame with feature_vector column.

        Returns:
            Tuple[DataFrame, StandardScaler]: (scaled_df, scaler_model)
        """
        logger.info("Scaling features using StandardScaler...")

        try:
            # Create scaler
            scaler = StandardScaler(
                inputCol="feature_vector",
                outputCol="scaled_features",
                withMean=True,
                withStd=True,
            )

            # Fit and transform
            scaler_model = scaler.fit(df)
            df_scaled = scaler_model.transform(df)

            # Replace original features with scaled
            df_scaled = df_scaled.drop("feature_vector")
            df_scaled = df_scaled.withColumnRenamed("scaled_features", "features")

            logger.info("Feature scaling complete")

            return df_scaled, scaler_model

        except Exception as e:
            logger.error(f"Failed to scale features: {str(e)}")
            raise

    @staticmethod
    def prepare_for_training(df: DataFrame) -> DataFrame:
        """
        Prepare data for model training (ensure correct column types).

        Args:
            df (DataFrame): Processed DataFrame.

        Returns:
            DataFrame: Ready for training DataFrame.
        """
        logger.info("Preparing data for training...")

        try:
            from pyspark.sql.functions import col as spark_col
            from pyspark.ml.feature import StringIndexer

            # StringIndexer for labels
            indexer = StringIndexer(
                inputCol="label",
                outputCol="label_index",
                handleInvalid="skip",
            )

            df = indexer.fit(df).transform(df)
            df = df.drop("label")
            df = df.withColumnRenamed("label_index", "label")

            logger.info("Data preparation complete")
            df.show(n=3, truncate=False)

            return df

        except Exception as e:
            logger.error(f"Failed to prepare data for training: {str(e)}")
            raise

    @staticmethod
    def run(spark: SparkSession) -> Tuple[DataFrame, DataFrame]:
        """
        Execute complete data processing pipeline.

        Args:
            spark (SparkSession): Spark session.

        Returns:
            Tuple[DataFrame, DataFrame]: (train_df, test_df) ready for model training.
        """
        logger.info("=" * 60)
        logger.info("PHASE 3: DATA PROCESSING")
        logger.info("=" * 60)

        timer_key = "data_processing"
        LoggerSetup.start_timer(timer_key)

        try:
            # Load features
            try:
                df = DataProcessingPipeline.load_features_from_parquet(spark)
            except Exception:
                logger.warning("Could not load from Parquet, trying MongoDB...")
                df = DataProcessingPipeline.load_features_from_mongodb(spark)

            # Analyze distribution
            DataProcessingPipeline.analyze_class_distribution(df)

            # Handle imbalance
            df = DataProcessingPipeline.handle_class_imbalance(df)

            # Cache after processing
            SparkManager.cache_dataframe(df)

            # Create feature vectors
            df = DataProcessingPipeline.create_feature_vector_column(df)

            # Scale features
            df_scaled, _ = DataProcessingPipeline.scale_features(df)

            # Prepare labels
            df_prepared = DataProcessingPipeline.prepare_for_training(df_scaled)

            # Split into train/test
            train_df, test_df = DataProcessingPipeline.split_train_test(df_prepared)

            # Cache train/test
            SparkManager.cache_dataframe(train_df)
            SparkManager.cache_dataframe(test_df)

            # Save processed datasets to Parquet
            train_df.write.mode("overwrite").parquet(str(Config.PARQUET_DIR / "train_data"))
            test_df.write.mode("overwrite").parquet(str(Config.PARQUET_DIR / "test_data"))

            elapsed = LoggerSetup.end_timer(
                timer_key, logger, "Data Processing Phase"
            )

            logger.info("Data processing complete")
            logger.info("=" * 60)

            return train_df, test_df

        except Exception as e:
            logger.error(f"Data processing pipeline failed: {str(e)}")
            raise


if __name__ == "__main__":
    spark = SparkManager.get_session()
    try:
        train_df, test_df = DataProcessingPipeline.run(spark)
        logger.info(f"Processing complete: {train_df.count()} train, {test_df.count()} test")
    finally:
        SparkManager.stop_session()
