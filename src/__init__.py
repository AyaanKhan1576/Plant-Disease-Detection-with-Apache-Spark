"""
Distributed Plant Disease Detection Pipeline

A production-quality distributed ML system for automated plant disease detection
using Apache Spark, MongoDB, Spark MLlib, and Streamlit.
"""

__version__ = "1.0.0"
__author__ = "Academic Project"
__description__ = "Distributed Plant Disease Detection using Spark MLlib"

from src.config.settings import Config
from src.utils import LoggerSetup, get_logger, SparkManager, MongoDBManager, ImageProcessor
from src.pipelines import (
    DataIngestionPipeline,
    FeatureEngineeringPipeline,
    DataProcessingPipeline,
    ModelTrainingPipeline,
)

__all__ = [
    "Config",
    "LoggerSetup",
    "get_logger",
    "SparkManager",
    "MongoDBManager",
    "ImageProcessor",
    "DataIngestionPipeline",
    "FeatureEngineeringPipeline",
    "DataProcessingPipeline",
    "ModelTrainingPipeline",
]
