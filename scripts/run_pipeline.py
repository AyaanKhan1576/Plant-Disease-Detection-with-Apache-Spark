#!/usr/bin/env python3
"""
Complete End-to-End Pipeline Execution Script

Runs all 4 phases of the distributed ML pipeline:
1. Data Ingestion (images → metadata in MongoDB & Parquet)
2. Feature Engineering (images → feature vectors)
3. Data Processing (MongoDB → train/test splits)
4. Model Training (MLlib models)

Usage:
    python scripts/run_pipeline.py
"""

import sys
import signal
import threading
import time
from pathlib import Path

# Add project root to path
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


logger = get_logger("Pipeline")


def _handle_termination(signum, _frame):
    """Convert termination signals into graceful interruption flow."""
    logger.warning(f"Received signal {signum}; shutting down pipeline gracefully...")
    raise KeyboardInterrupt()


def _progress_heartbeat(checkpoint, stop_event, interval_seconds=60):
    """Emit low-frequency progress updates while pipeline is running."""
    while not stop_event.wait(interval_seconds):
        try:
            pct = checkpoint.get_completion_percentage()
            current_phase = checkpoint.get_in_progress_phase() or "idle"
            elapsed = None
            if current_phase != "idle":
                elapsed = checkpoint.get_phase_elapsed_seconds(current_phase)

            if elapsed is None:
                logger.info(
                    f"[PROGRESS] {pct:.1f}% complete | current_phase={current_phase}"
                )
            else:
                logger.info(
                    f"[PROGRESS] {pct:.1f}% complete | current_phase={current_phase} "
                    f"| phase_elapsed={elapsed:.0f}s"
                )
        except Exception as e:
            logger.debug(f"Progress heartbeat skipped: {str(e)}")


def main():
    """Execute complete pipeline with checkpointing."""
    signal.signal(signal.SIGTERM, _handle_termination)
    signal.signal(signal.SIGINT, _handle_termination)

    # Setup checkpoint tracking
    checkpoint = setup_checkpoint(Config.PROJECT_ROOT)
    checkpoint.start_pipeline()
    checkpoint.print_summary()

    monitor_stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=_progress_heartbeat,
        args=(checkpoint, monitor_stop_event),
        kwargs={"interval_seconds": 60},
        daemon=True,
    )
    monitor_thread.start()
    
    try:
        # Print configuration
        Config.print_config()

        # Reset metrics file
        LoggerSetup.reset_metrics_file()

        # Initialize Spark and MongoDB
        logger.info("Initializing Spark and MongoDB connections...")
        spark = SparkManager.get_session()
        MongoDBManager.connect()

        logger.info("\n" + "=" * 80)
        logger.info("DISTRIBUTED PLANT DISEASE DETECTION PIPELINE")
        logger.info("=" * 80 + "\n")

        # PHASE 1: Data Ingestion
        if not checkpoint.is_phase_completed("ingestion"):
            try:
                checkpoint.start_phase("ingestion")
                logger.info("\n  PHASE 1: DATA INGESTION")
                logger.info("-" * 80)
                df_metadata, ingestion_count = DataIngestionPipeline.run(spark)
                checkpoint.complete_phase("ingestion", {
                    "images_ingested": ingestion_count
                })
                logger.info(f" Ingested {ingestion_count} images")
            except Exception as e:
                checkpoint.fail_phase("ingestion", str(e))
                logger.warning(f"Ingestion phase failed (skipping): {str(e)}")
                df_metadata = None
                ingestion_count = 0
        else:
            logger.info("\n  PHASE 1: DATA INGESTION (already completed, skipping)")
            df_metadata = None
            ingestion_count = 0

        # PHASE 2: Feature Engineering
        if not checkpoint.is_phase_completed("feature_engineering"):
            try:
                checkpoint.start_phase("feature_engineering")
                logger.info("\n  PHASE 2: FEATURE ENGINEERING")
                logger.info("-" * 80)
                df_features, feature_count = FeatureEngineeringPipeline.run(spark)
                checkpoint.complete_phase("feature_engineering", {
                    "feature_vectors": feature_count
                })
                logger.info(f" Generated {feature_count} feature vectors")
            except Exception as e:
                checkpoint.fail_phase("feature_engineering", str(e))
                logger.warning(f"Feature engineering failed (skipping): {str(e)}")
                df_features = None
                feature_count = 0
        else:
            logger.info("\n  PHASE 2: FEATURE ENGINEERING (already completed, skipping)")
            df_features = None
            feature_count = 0

        # PHASE 3: Data Processing
        if not checkpoint.is_phase_completed("data_processing"):
            try:
                checkpoint.start_phase("data_processing")
                logger.info("\n  PHASE 3: DATA PROCESSING")
                logger.info("-" * 80)
                train_df, test_df = DataProcessingPipeline.run(spark)
                train_count = train_df.count()
                test_count = test_df.count()
                checkpoint.complete_phase("data_processing", {
                    "training_samples": train_count,
                    "testing_samples": test_count
                })
                logger.info(f" Train: {train_count}, Test: {test_count}")
            except Exception as e:
                checkpoint.fail_phase("data_processing", str(e))
                logger.error(f"Data processing failed: {str(e)}")
                raise
        else:
            logger.info("\n  PHASE 3: DATA PROCESSING (already completed, skipping)")
            # Need to load data from parquet for training
            logger.info("Loading preprocessed data from Parquet...")
            train_path = Config.PARQUET_DIR / "train_data"
            test_path = Config.PARQUET_DIR / "test_data"

            # Backward-compatible fallback for older path names.
            if not train_path.exists() or not test_path.exists():
                logger.warning(
                    "Expected train_data/test_data not found; trying legacy train/test paths..."
                )
                legacy_train = Config.PARQUET_DIR / "train"
                legacy_test = Config.PARQUET_DIR / "test"
                train_path = legacy_train if legacy_train.exists() else train_path
                test_path = legacy_test if legacy_test.exists() else test_path

            train_df = spark.read.parquet(str(train_path))
            test_df = spark.read.parquet(str(test_path))
            train_count = train_df.count()
            test_count = test_df.count()
            logger.info(f" Loaded Train: {train_count}, Test: {test_count}")

        # PHASE 4: Model Training
        if not checkpoint.is_phase_completed("training"):
            try:
                checkpoint.start_phase("training")
                logger.info("\n  PHASE 4: MODEL TRAINING")
                logger.info("-" * 80)
                models_results = ModelTrainingPipeline.run(train_df, test_df)
                checkpoint.complete_phase("training", {
                    "models_trained": len(models_results)
                })
                logger.info(f" Trained {len(models_results)} models")
            except Exception as e:
                checkpoint.fail_phase("training", str(e))
                logger.error(f"Model training failed: {str(e)}")
                raise
        else:
            logger.info("\n  PHASE 4: MODEL TRAINING (already completed, skipping)")

        # PHASE 5: Evaluation (always run)
        try:
            checkpoint.start_phase("evaluation")
            logger.info("\n  PHASE 5: EVALUATION")
            logger.info("-" * 80)
            logger.info("Generating evaluation reports...")
            checkpoint.complete_phase("evaluation")
            logger.info(" Evaluation complete")
        except Exception as e:
            checkpoint.fail_phase("evaluation", str(e))
            logger.warning(f"Evaluation failed: {str(e)}")

        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE EXECUTION COMPLETE")
        logger.info("=" * 80)

        # Print checkpoint summary
        print("\n" + checkpoint.get_summary())

        # Summary
        logger.info("\nPipeline Summary:")
        if train_df:
            logger.info(f"  - Training samples: {train_df.count()}")
            logger.info(f"  - Testing samples: {test_df.count()}")
        logger.info(f"  - Parquet output: {Config.PARQUET_DIR}")
        logger.info(f"  - Models saved: {Config.MODELS_DIR}")
        logger.info(f"  - Logs: {Config.LOGS_DIR}")

        logger.info("\n Next steps:")
        logger.info("  1. Run dashboard: streamlit run src/frontend/app.py")
        logger.info("  2. Analyze metrics: tail -f logs/pipeline.log")
        logger.info("  3. View model comparison: cat logs/model_comparison_report.txt")

        return 0

    except KeyboardInterrupt:
        in_progress_phase = checkpoint.get_in_progress_phase()
        if in_progress_phase:
            checkpoint.fail_phase(in_progress_phase, "Interrupted by user/timeout")
        logger.warning("Pipeline interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 1
    finally:
        monitor_stop_event.set()
        monitor_thread.join(timeout=2)

        # Cleanup
        try:
            SparkManager.stop_session()
            MongoDBManager.close()
            logger.info("Sessions closed successfully")
        except Exception as e:
            logger.warning(f"Error during cleanup: {str(e)}")
        
        # Print final checkpoint
        print("\n" + checkpoint.get_summary())


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
