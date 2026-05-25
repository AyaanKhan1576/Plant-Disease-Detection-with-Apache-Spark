# Distributed Plant Disease Detection with Apache Spark MLlib

End-to-end CPU-only distributed machine learning pipeline for classifying PlantVillage leaf images with Apache Spark, MongoDB, Parquet, and Streamlit.

This repository is a course assignment built to process a large image dataset without TensorFlow, PyTorch, Keras, or CNNs. It uses Spark MLlib for the full training workflow and keeps the project resumable through checkpoints and persisted intermediate data.

## What This Project Does

1. Loads 53K+ plant images with Spark `binaryFile`.
2. Extracts image metadata such as path, label, and size.
3. Stores metadata in MongoDB and Parquet.
4. Converts each image to grayscale, resizes it to 64x64, flattens it to a 4096-value feature vector, and normalizes the values.
5. Balances classes, creates an 80/20 train-test split, and caches processed data.
6. Trains two Spark MLlib models: Logistic Regression and Random Forest.
7. Evaluates the models with accuracy, precision, recall, F1-score, and a model comparison report.
8. Serves predictions through a Streamlit frontend.

## Pipeline Overview

```mermaid
flowchart TD
    A[PlantVillage images] --> B[Spark ingestion]
    B --> C[MongoDB metadata]
    B --> D[Parquet images metadata]
    C --> E[Feature engineering]
    E --> F[Parquet feature vectors]
    F --> G[Data processing]
    G --> H[Train / test split]
    H --> I[Model training]
    I --> J[Logistic Regression]
    I --> K[Random Forest]
    J --> L[Streamlit prediction app]
    K --> L
```

## Repository Layout

- `src/pipelines/` - ingestion, feature engineering, processing, and training logic
- `src/frontend/` - Streamlit inference UI
- `src/config/` - central configuration and paths
- `scripts/` - setup, pipeline, and frontend entry points
- `tests/` - component and smoke tests
- `data/plantvillage_no_background/` - PlantVillage dataset location
- `parquet/` - generated Parquet outputs
- `models_output/` - trained Spark model artifacts
- `logs/` - pipeline progress, metrics, and comparison reports

## Requirements

- Python 3.12
- Java 11 or 17
- MongoDB running locally
- Python packages from `requirements.txt`
- Enough disk space for the image dataset and generated artifacts

Recommended hardware is 4+ CPU cores, 8 GB+ RAM, and around 60 GB of free disk space.

## Setup

```bash
cd /home/ayaan/University/Big_Data_Analytics/Assignment_04
source venv/bin/activate
pip install -r requirements.txt
```

Make sure the dataset is available at `data/plantvillage_no_background/` and start MongoDB before running any pipeline steps.

```bash
sudo service mongod start
# or
sudo systemctl start mongod
```

Run the quick environment check to confirm the local setup is ready:

```bash
python scripts/quickstart.py
```

## Run The Project

### Full Pipeline

This is the main end-to-end run. It resumes from checkpoints if interrupted.

```bash
python scripts/run_pipeline.py
```

### Individual Stages

Run a specific stage when you only need part of the workflow:

```bash
python scripts/run_feature_engineering.py
python scripts/run_training.py
```

### Launch The Frontend

```bash
./launch_frontend.sh
```

Then open `http://localhost:8501` in your browser.

## Verification

Use these commands to confirm the system is working:

```bash
python verify_system.py
python tests/test_components.py
python tests/test_pipeline_simple.py
```

The verification scripts validate the environment, the data pipeline, the trained models, and prediction flow.

## Generated Outputs

The following directories are created during normal use and are intentionally not meant for Git:

- `parquet/images_metadata/`
- `parquet/feature_vectors/`
- `parquet/train_data/`
- `parquet/test_data/`
- `models_output/`
- `logs/`

## Notes

- The pipeline is CPU-only and Spark MLlib-based by design.
- The feature representation is intentionally simple, so the reported accuracy is moderate rather than CNN-level.
- Checkpoint state is stored in `logs/pipeline_progress.json`, which allows safe resume after interruption.
- If memory pressure appears during training, reduce Spark memory or run with a smaller sample using `SAMPLE_SIZE=1000 python scripts/run_pipeline.py`.

## Troubleshooting

- If MongoDB connection fails, start the service again and rerun `python scripts/quickstart.py`.
- If the frontend cannot load a model, rerun `python scripts/run_training.py` or the full pipeline.
- If you want a clean rerun, remove the generated Parquet, model, and log outputs, then rerun the pipeline.

## Result Summary

The project trains and compares two Spark MLlib classifiers for plant disease prediction:

- Logistic Regression
- Random Forest

Random Forest is the stronger model in the current run, while Logistic Regression is faster and smaller. Both are designed to work within the assignment constraint of no deep learning libraries.