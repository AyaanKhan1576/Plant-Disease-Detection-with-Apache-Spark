"""
Spark session manager for creating and configuring Spark instances.

Provides:
- Centralized Spark session creation
- Configuration management
- Session lifecycle management
- Caching utilities
"""

from typing import Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.storagelevel import StorageLevel

from src.config.settings import Config
from src.utils.logger import get_logger


logger = get_logger("SparkManager")


class SparkManager:
    """Manages Spark session lifecycle and configuration."""

    _session: Optional[SparkSession] = None

    @classmethod
    def get_session(cls) -> SparkSession:
        """
        Get or create a Spark session.

        Returns:
            SparkSession: Configured Spark session.
        """
        if cls._session is not None:
            return cls._session

        logger.info("Creating Spark session...")

        try:
            configs = Config.get_spark_configs()

            builder = SparkSession.builder
            for key, value in configs.items():
                builder = builder.config(key, value)

            cls._session = builder.getOrCreate()

            logger.info(f"Spark version: {cls._session.version}")
            logger.info(
                f"Spark UI: http://localhost:4040 (if available)"
            )
            logger.info("Spark session created successfully")

            return cls._session

        except Exception as e:
            logger.error(f"Failed to create Spark session: {str(e)}")
            raise

    @classmethod
    def stop_session(cls) -> None:
        """Gracefully stop the Spark session."""
        if cls._session is not None:
            logger.info("Stopping Spark session...")
            cls._session.stop()
            cls._session = None
            logger.info("Spark session stopped")

    @classmethod
    def cache_dataframe(
        cls, df: DataFrame, storage_level: str = None
    ) -> DataFrame:
        """
        Cache a DataFrame in memory.

        Args:
            df (DataFrame): DataFrame to cache.
            storage_level (str): Storage level. Defaults to config value.

        Returns:
            DataFrame: Cached DataFrame.
        """
        if not Config.CACHE_ENABLED:
            return df

        level = storage_level or Config.CACHE_STORAGE_LEVEL

        if level == "MEMORY":
            df.cache()
        elif level == "MEMORY_AND_DISK":
            df.persist(StorageLevel.MEMORY_AND_DISK)
        elif level == "DISK_ONLY":
            df.persist(StorageLevel.DISK_ONLY)
        else:
            df.cache()

        logger.debug(f"Cached DataFrame with {df.count()} rows")
        return df

    @classmethod
    def unpersist_dataframe(cls, df: DataFrame) -> DataFrame:
        """
        Remove a cached DataFrame from memory.

        Args:
            df (DataFrame): DataFrame to unpersist.

        Returns:
            DataFrame: Unpersisted DataFrame.
        """
        df.unpersist()
        return df

    @classmethod
    def get_partitions_info(cls, df: DataFrame) -> dict:
        """
        Get information about DataFrame partitioning.

        Args:
            df (DataFrame): DataFrame to analyze.

        Returns:
            dict: Partition information including count and distribution.
        """
        num_partitions = df.rdd.getNumPartitions()
        row_counts = df.rdd.mapPartitions(
            lambda it: [sum(1 for _ in it)]
        ).collect()

        return {
            "num_partitions": num_partitions,
            "row_counts_per_partition": row_counts,
            "total_rows": sum(row_counts),
            "average_rows_per_partition": sum(row_counts) / num_partitions
            if num_partitions > 0
            else 0,
        }

    @classmethod
    def repartition_dataframe(cls, df: DataFrame, num_partitions: int) -> DataFrame:
        """
        Repartition a DataFrame.

        Args:
            df (DataFrame): DataFrame to repartition.
            num_partitions (int): Number of target partitions.

        Returns:
            DataFrame: Repartitioned DataFrame.
        """
        logger.info(f"Repartitioning to {num_partitions} partitions")
        new_df = df.repartition(num_partitions)
        logger.info(
            f"Repartition complete. "
            f"New partitions: {new_df.rdd.getNumPartitions()}"
        )
        return new_df

    @classmethod
    def get_session_config(cls) -> dict:
        """
        Get current Spark session configuration.

        Returns:
            dict: Spark configuration.
        """
        session = cls.get_session()
        return dict(session.sparkContext.getConf().getAll())


if __name__ == "__main__":
    spark = SparkManager.get_session()
    print(f"Spark session: {spark}")
    SparkManager.stop_session()
