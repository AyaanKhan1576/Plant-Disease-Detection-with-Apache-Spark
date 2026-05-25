#!/usr/bin/env python3
"""
Quick Start Guide for the Pipeline

This script validates your environment and helps you get started quickly.

Usage:
    python scripts/quickstart.py
"""

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f" Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f" Python version too old: {version.major}.{version.minor}")
        print("   Required: Python 3.8 or higher")
        return False


def check_required_packages():
    """Check if required packages are installed."""
    required = [
        "pyspark",
        "pymongo",
        "numpy",
        "pandas",
        "PIL",
        "streamlit",
        "matplotlib",
    ]

    print("\nChecking required packages:")
    all_installed = True

    for package in required:
        try:
            __import__(package)
            print(f"   {package}")
        except ImportError:
            print(f"   {package} - MISSING")
            all_installed = False

    return all_installed


def check_dataset():
    """Check if dataset exists."""
    from src.config.settings import Config

    print("\nChecking dataset:")
    if Config.DATASET_DIR.exists():
        subdirs = list(Config.DATASET_DIR.glob("*/"))
        image_count = len(list(Config.DATASET_DIR.glob("**/*.png"))) + len(
            list(Config.DATASET_DIR.glob("**/*.jpg"))
        )
        print(f"   Dataset found: {Config.DATASET_DIR}")
        print(f"     - Classes: {len(subdirs)}")
        print(f"     - Images: {image_count}")
        return True
    else:
        print(f"   Dataset not found: {Config.DATASET_DIR}")
        return False


def check_mongodb():
    """Check MongoDB connection."""
    from src.utils.mongo_manager import MongoDBManager
    from src.config.settings import Config

    print("\nChecking MongoDB:")
    try:
        db = MongoDBManager.connect()
        print(f"   Connected to {Config.MONGO_URI}")
        MongoDBManager.close()
        return True
    except Exception as e:
        print(f"   MongoDB connection failed: {str(e)}")
        print("     Ensure MongoDB is running: mongosh")
        return False


def check_spark():
    """Check Spark installation."""
    from src.utils.spark_manager import SparkManager

    print("\nChecking Spark:")
    try:
        spark = SparkManager.get_session()
        version = spark.version
        print(f"   Spark {version}")
        SparkManager.stop_session()
        return True
    except Exception as e:
        print(f"   Spark initialization failed: {str(e)}")
        return False


def check_directories():
    """Check output directories."""
    from src.config.settings import Config

    print("\nChecking directories:")
    required_dirs = [
        ("Parquet", Config.PARQUET_DIR),
        ("Models", Config.MODELS_DIR),
        ("Logs", Config.LOGS_DIR),
    ]

    for name, path in required_dirs:
        if path.exists():
            print(f"   {name}: {path}")
        else:
            try:
                path.mkdir(parents=True, exist_ok=True)
                print(f"   {name} (created): {path}")
            except Exception as e:
                print(f"   {name}: Failed to create - {str(e)}")


def print_next_steps():
    """Print next steps for user."""
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)

    print("""
1. Run the full pipeline:
   python scripts/run_pipeline.py

2. Or run individual phases:
   python scripts/run_feature_engineering.py
   python scripts/run_training.py

3. Launch the web interface:
   streamlit run src/frontend/app.py
   Then open: http://localhost:8501

4. View logs and metrics:
   tail -f logs/pipeline.log
   cat logs/runtime_metrics.txt
   cat logs/model_comparison_report.txt

5. Monitor MongoDB:
   mongosh
   > show databases
   > use plant_disease_db
   > show collections
    """)


def print_system_info():
    """Print system information."""
    from src.config.settings import Config

    print("\n" + "=" * 70)
    print("SYSTEM CONFIGURATION")
    print("=" * 70)

    Config.print_config()


def main():
    """Run all checks."""
    print("=" * 70)
    print("DISTRIBUTED PLANT DISEASE DETECTION - QUICKSTART")
    print("=" * 70)

    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_required_packages),
        ("Dataset", check_dataset),
        ("MongoDB", check_mongodb),
        ("Spark", check_spark),
    ]

    results = []
    for name, check_func in checks:
        print(f"\n{name}...")
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"   Error: {str(e)}")
            results.append((name, False))

    check_directories()

    print("\n" + "=" * 70)
    print("CHECK SUMMARY")
    print("=" * 70)

    all_passed = True
    for name, result in results:
        status = " PASS" if result else " FAIL"
        print(f"{name:<25} {status}")
        if not result:
            all_passed = False

    if all_passed:
        print("\n All checks passed! You're ready to run the pipeline.")
        print_next_steps()
    else:
        print("\n Some checks failed. Please fix the issues above.")
        print("   Common fixes:")
        print("   - Install packages: pip install -r requirements.txt")
        print("   - Start MongoDB: mongosh")
        print("   - Check dataset: ls data/plantvillage_no_background/")

    print_system_info()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nQuickstart cancelled")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {str(e)}")
        sys.exit(1)
