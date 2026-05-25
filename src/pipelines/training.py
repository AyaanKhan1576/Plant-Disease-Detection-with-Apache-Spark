"""
Phase 4: Model Training Pipeline

Trains multiple Spark MLlib models for plant disease classification.

Models:
1. Logistic Regression
2. Random Forest

Uses Spark ML Pipelines with StringIndexer and VectorAssembler.
"""

from typing import Tuple, Dict, Any
from datetime import datetime
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)

from src.config.settings import Config
from src.utils.logger import get_logger, LoggerSetup
from src.utils.spark_manager import SparkManager
from src.utils.mongo_manager import MongoDBManager


logger = get_logger("ModelTrainingPipeline")


class ModelTrainingPipeline:
    """Handles model training and evaluation."""

    @staticmethod
    def train_logistic_regression(
        train_df: DataFrame, features_col: str = "features", label_col: str = "label"
    ) -> Tuple[object, float]:
        """
        Train Logistic Regression model.

        Args:
            train_df (DataFrame): Training DataFrame.
            features_col (str): Features column name.
            label_col (str): Label column name.

        Returns:
            Tuple[model, training_time]: Trained model and training time.
        """
        logger.info("Training Logistic Regression model...")

        timer_key = "logistic_regression_training"
        LoggerSetup.start_timer(timer_key)

        try:
            params = Config.LOGISTIC_REGRESSION_PARAMS

            lr = LogisticRegression(
                featuresCol=features_col,
                labelCol=label_col,
                maxIter=params["maxIter"],
                regParam=params["regParam"],
                elasticNetParam=params["elasticNetParam"],
                threshold=params["threshold"],
            )

            model = lr.fit(train_df)

            elapsed = LoggerSetup.end_timer(
                timer_key, logger, "Logistic Regression Training"
            )

            logger.info(f"Logistic Regression trained successfully in {elapsed:.2f}s")
            try:
                # Binary logistic regression path
                logger.info(
                    f"Coefficients: {model.coefficients[:5]}... (showing first 5)"
                )
                logger.info(f"Intercept: {model.intercept}")
            except Exception:
                # Multinomial logistic regression path
                coef_matrix = model.coefficientMatrix
                intercept_vector = model.interceptVector
                logger.info(
                    "Coefficient matrix shape: "
                    f"({coef_matrix.numRows}, {coef_matrix.numCols})"
                )
                if coef_matrix.numRows > 0:
                    first_row_preview = coef_matrix.toArray()[0][:5].tolist()
                    logger.info(
                        "First class coefficients: "
                        f"{first_row_preview}... (showing first 5)"
                    )
                logger.info(
                    "Intercept vector size: "
                    f"{getattr(intercept_vector, 'size', len(intercept_vector))}"
                )

            return model, elapsed

        except Exception as e:
            logger.error(f"Failed to train Logistic Regression: {str(e)}")
            raise

    @staticmethod
    def train_random_forest(
        train_df: DataFrame, features_col: str = "features", label_col: str = "label"
    ) -> Tuple[object, float]:
        """
        Train Random Forest model.

        Args:
            train_df (DataFrame): Training DataFrame.
            features_col (str): Features column name.
            label_col (str): Label column name.

        Returns:
            Tuple[model, training_time]: Trained model and training time.
        """
        logger.info("Training Random Forest model...")

        timer_key = "random_forest_training"
        LoggerSetup.start_timer(timer_key)

        try:
            params = Config.RANDOM_FOREST_PARAMS

            def _build_rf(rf_params: Dict[str, Any]) -> RandomForestClassifier:
                return RandomForestClassifier(
                    featuresCol=features_col,
                    labelCol=label_col,
                    numTrees=rf_params["numTrees"],
                    maxDepth=rf_params["maxDepth"],
                    maxBins=rf_params["maxBins"],
                    minInstancesPerNode=rf_params["minInstancesPerNode"],
                    subsamplingRate=rf_params["subsamplingRate"],
                    featureSubsetStrategy=rf_params["featureSubsetStrategy"],
                    seed=rf_params["seed"],
                )

            rf = _build_rf(params)

            try:
                model = rf.fit(train_df)
            except Exception as rf_error:
                err_text = str(rf_error)
                if "OutOfMemoryError" in err_text or "Java heap space" in err_text:
                    fallback_params = {
                        "numTrees": max(10, int(params["numTrees"] // 2)),
                        "maxDepth": min(10, int(params["maxDepth"])),
                        "maxBins": min(16, int(params["maxBins"])),
                        "minInstancesPerNode": max(2, int(params["minInstancesPerNode"])),
                        "subsamplingRate": min(0.7, float(params["subsamplingRate"])),
                        "featureSubsetStrategy": "sqrt",
                        "seed": int(params["seed"]),
                    }
                    logger.warning(
                        "Random Forest hit memory limits; retrying with reduced params: "
                        f"{fallback_params}"
                    )
                    rf = _build_rf(fallback_params)
                    model = rf.fit(train_df)
                else:
                    raise

            elapsed = LoggerSetup.end_timer(
                timer_key, logger, "Random Forest Training"
            )

            logger.info(f"Random Forest trained successfully in {elapsed:.2f}s")
            logger.info(f"Number of trees: {model.numTrees}")
            logger.info(f"Tree depths: {[t.depth for t in model.trees[:3]]}... (showing first 3)")

            return model, elapsed

        except Exception as e:
            logger.error(f"Failed to train Random Forest: {str(e)}")
            raise

    @staticmethod
    def evaluate_model(
        model: object,
        test_df: DataFrame,
        model_name: str = "Model",
        features_col: str = "features",
        label_col: str = "label",
        prediction_col: str = "prediction",
    ) -> Dict[str, float]:
        """
        Evaluate model performance on test set.

        Args:
            model: Trained model.
            test_df (DataFrame): Test DataFrame.
            model_name (str): Name of model for logging.
            features_col (str): Features column.
            label_col (str): Label column.
            prediction_col (str): Prediction column.

        Returns:
            Dict[str, float]: Evaluation metrics.
        """
        logger.info(f"Evaluating {model_name}...")

        try:
            # Make predictions
            predictions = model.transform(test_df)

            # Multiclass classification evaluator
            evaluator_acc = MulticlassClassificationEvaluator(
                labelCol=label_col,
                predictionCol=prediction_col,
                metricName="accuracy",
            )

            evaluator_prec = MulticlassClassificationEvaluator(
                labelCol=label_col,
                predictionCol=prediction_col,
                metricName="weightedPrecision",
            )

            evaluator_recall = MulticlassClassificationEvaluator(
                labelCol=label_col,
                predictionCol=prediction_col,
                metricName="weightedRecall",
            )

            evaluator_f1 = MulticlassClassificationEvaluator(
                labelCol=label_col,
                predictionCol=prediction_col,
                metricName="f1",
            )

            accuracy = evaluator_acc.evaluate(predictions)
            precision = evaluator_prec.evaluate(predictions)
            recall = evaluator_recall.evaluate(predictions)
            f1 = evaluator_f1.evaluate(predictions)

            metrics = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

            logger.info(f"{model_name} Evaluation Results:")
            logger.info(f"  Accuracy: {accuracy:.4f}")
            logger.info(f"  Precision: {precision:.4f}")
            logger.info(f"  Recall: {recall:.4f}")
            logger.info(f"  F1-Score: {f1:.4f}")

            return metrics

        except Exception as e:
            logger.error(f"Failed to evaluate {model_name}: {str(e)}")
            raise

    @staticmethod
    def save_model(model: object, model_name: str) -> str:
        """
        Save trained model to disk.

        Args:
            model: Trained model.
            model_name (str): Name for model (e.g., 'logistic_regression').

        Returns:
            str: Path where model was saved.
        """
        logger.info(f"Saving {model_name} model...")

        try:
            model_path = Config.MODELS_DIR / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            model_path_str = str(model_path)

            model.save(model_path_str)

            logger.info(f"Model saved to {model_path_str}")
            return model_path_str

        except Exception as e:
            logger.error(f"Failed to save {model_name} model: {str(e)}")
            raise

    @staticmethod
    def store_model_metadata(
        model_name: str, metrics: Dict[str, float], model_path: str, training_time: float
    ) -> None:
        """
        Store model metadata in MongoDB.

        Args:
            model_name (str): Model name.
            metrics (Dict): Evaluation metrics.
            model_path (str): Path to saved model.
            training_time (float): Training time in seconds.
        """
        try:
            metadata = {
                "model_name": model_name,
                "model_path": model_path,
                "metrics": metrics,
                "training_time": training_time,
                "timestamp": datetime.utcnow(),
                "config": {
                    "image_size": Config.IMAGE_SIZE,
                    "train_test_split": Config.TRAIN_TEST_SPLIT,
                    "random_seed": Config.RANDOM_SEED,
                },
            }

            MongoDBManager.insert_one(
                Config.MONGO_COLLECTION_MODELS, metadata
            )

            logger.info(f"Stored metadata for {model_name} in MongoDB")

        except Exception as e:
            logger.warning(f"Could not store model metadata: {str(e)}")

    @staticmethod
    def create_comparison_report(
        models_results: Dict[str, Dict[str, Any]]
    ) -> str:
        """
        Create a comparison report for all trained models.

        Args:
            models_results (Dict): Results from all models.

        Returns:
            str: Formatted comparison report.
        """
        logger.info("Creating model comparison report...")

        report = "\n" + "=" * 70 + "\n"
        report += "MODEL COMPARISON REPORT\n"
        report += "=" * 70 + "\n\n"

        # Create comparison table
        report += f"{'Model Name':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}\n"
        report += "-" * 70 + "\n"

        best_accuracy = 0
        best_model = ""

        for model_name, results in models_results.items():
            accuracy = results["metrics"]["accuracy"]
            precision = results["metrics"]["precision"]
            recall = results["metrics"]["recall"]
            f1 = results["metrics"]["f1"]

            report += (
                f"{model_name:<20} "
                f"{accuracy:<12.4f} "
                f"{precision:<12.4f} "
                f"{recall:<12.4f} "
                f"{f1:<12.4f}\n"
            )

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = model_name

        report += "-" * 70 + "\n"
        report += f"BEST MODEL: {best_model} (Accuracy: {best_accuracy:.4f})\n"
        report += "=" * 70 + "\n"

        return report

    @staticmethod
    def run(
        train_df: DataFrame, test_df: DataFrame
    ) -> Dict[str, Dict[str, Any]]:
        """
        Execute complete model training pipeline.

        Args:
            train_df (DataFrame): Training DataFrame.
            test_df (DataFrame): Test DataFrame.

        Returns:
            Dict: Results from all models (metrics, training times, etc.)
        """
        logger.info("=" * 60)
        logger.info("PHASE 4: MODEL TRAINING")
        logger.info("=" * 60)

        models_results = {}

        try:
            # Train Logistic Regression
            lr_model, lr_time = ModelTrainingPipeline.train_logistic_regression(
                train_df
            )
            lr_metrics = ModelTrainingPipeline.evaluate_model(
                lr_model, test_df, "Logistic Regression"
            )
            lr_path = ModelTrainingPipeline.save_model(
                lr_model, "logistic_regression"
            )
            ModelTrainingPipeline.store_model_metadata(
                "logistic_regression", lr_metrics, lr_path, lr_time
            )

            models_results["Logistic Regression"] = {
                "model": lr_model,
                "metrics": lr_metrics,
                "training_time": lr_time,
                "path": lr_path,
            }

            logger.info("\n" + "-" * 60 + "\n")

            # Train Random Forest
            rf_model, rf_time = ModelTrainingPipeline.train_random_forest(
                train_df
            )
            rf_metrics = ModelTrainingPipeline.evaluate_model(
                rf_model, test_df, "Random Forest"
            )
            rf_path = ModelTrainingPipeline.save_model(
                rf_model, "random_forest"
            )
            ModelTrainingPipeline.store_model_metadata(
                "random_forest", rf_metrics, rf_path, rf_time
            )

            models_results["Random Forest"] = {
                "model": rf_model,
                "metrics": rf_metrics,
                "training_time": rf_time,
                "path": rf_path,
            }

            # Create comparison report
            report = ModelTrainingPipeline.create_comparison_report(models_results)
            logger.info(report)

            # Save report to file
            report_path = Config.LOGS_DIR / "model_comparison_report.txt"
            with open(report_path, "w") as f:
                f.write(report)
            logger.info(f"Saved report to {report_path}")

            logger.info("=" * 60)

            return models_results

        except Exception as e:
            logger.error(f"Model training pipeline failed: {str(e)}")
            raise


if __name__ == "__main__":
    from src.pipelines.data_processing import DataProcessingPipeline
    from src.utils.spark_manager import SparkManager

    spark = SparkManager.get_session()
    try:
        train_df, test_df = DataProcessingPipeline.run(spark)
        results = ModelTrainingPipeline.run(train_df, test_df)
        logger.info("Model training complete")
    finally:
        SparkManager.stop_session()
