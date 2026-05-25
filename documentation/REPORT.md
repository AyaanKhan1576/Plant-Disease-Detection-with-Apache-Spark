# Distributed Plant Disease Detection using Spark MLlib

A production-style distributed ML pipeline for plant disease classification using Apache Spark, MongoDB, Spark MLlib, and Streamlit.

**Architecture:** Dataset → Spark Ingestion → MongoDB → Feature Engineering → Data Processing → Training → Evaluation → Streamlit Frontend

**Constraints:** No TensorFlow, PyTorch, Keras, or CNNs. CPU-based pipeline using Spark MLlib only.

---

## Table of Contents
1. [Quick Start](#quick-start)
2. [System Requirements](#system-requirements)
3. [Pipeline Overview](#pipeline-overview)
4. [Troubleshooting & Recovery](#troubleshooting--recovery)
5. [Verification & Testing](#verification--testing)
6. [Model Performance](#model-performance)
7. [Project Structure](#project-structure)
8. [Implementation Details](#implementation-details)

---

## Quick Start

### Prerequisites
- Python 3.12
- Java 11 or 17
- MongoDB
- ~60GB disk space (50K+ images)

### Setup (5 minutes)

```bash
cd /home/ayaan/University/Big_Data_Analytics/Assignment_04
source venv/bin/activate
python scripts/quickstart.py
```

### Run Full Pipeline (30-45 minutes)

```bash
# Start MongoDB
sudo service mongod start

# Run pipeline (auto-resumes from checkpoints)
python scripts/run_pipeline.py

# In another terminal, monitor progress
tail -f logs/pipeline.log
```

### Launch Prediction Frontend (Immediate)

```bash
./launch_frontend.sh
# Open http://localhost:8501
```

---

## System Requirements

### Environment
- **PySpark:** 3.5.0
- **Python:** 3.12.3
- **PyMongo:** 4.16.0+
- **Streamlit:** 1.55.0+
- **Java:** 11 or 17 (no special configuration)

### Hardware
- **CPU:** 4+ cores (Spark uses local[*])
- **RAM:** 8GB+ (driver=4GB, executor=4GB)
- **Disk:** 60GB (images + parquet + models)

### MongoDB
Must be running before pipeline execution:

```bash
sudo service mongod start
# Or if using systemd:
sudo systemctl start mongod
```

---

## Pipeline Overview

### Phase 1: Ingestion (Spark → MongoDB + Parquet)
- Load 50K+ images via Spark binaryFile
- Extract: path, label, size metadata
- Store in MongoDB and Parquet

```bash
python scripts/run_pipeline.py  # Runs all phases
```

### Phase 2: Feature Engineering
- Grayscale conversion
- Resize to 64×64
- Flatten to 4096-dim vectors
- Normalize pixel values to [0,1]
- Store in MongoDB and Parquet

### Phase 3: Data Processing
- Load processed features
- Analyze class distribution
- Train/test split (80/20)
- Feature scaling & caching

### Phase 4: Training
Implemented models:
- **Logistic Regression** (linear, interpretable)
- **Random Forest** (ensemble, nonlinear)

Both include:
- StringIndexer for labels
- VectorAssembler for features
- Full Spark ML Pipeline API

### Phase 5: Evaluation
Metrics:
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix per class
- Runtime comparison

---

## Troubleshooting & Recovery

### Resume After Interruption

The pipeline automatically checkpoints progress. To resume:

```bash
# Status stored in logs/pipeline_progress.json
python scripts/run_pipeline.py

# Automatically skips completed phases, retries failed ones
```

### Fresh Full Run (Reset Everything)

```bash
# 1) Stop any running processes (Ctrl+C)
# 2) Clean checkpoint
rm -f logs/pipeline_progress.json

# 3) Clean data artifacts
rm -rf parquet/images_metadata parquet/feature_vectors parquet/train parquet/test
rm -rf models_output/logistic_regression models_output/random_forest

# 4) Clean logs
rm -f logs/*.log logs/*.txt 2>/dev/null || true

# 5) Reset MongoDB
mongosh --quiet --eval 'db.getSiblingDB("plant_disease_db").dropDatabase()'

# 6) Run pipeline
python scripts/run_pipeline.py
```

### Common Issues

**Issue:** Spark starts but phases fail

```bash
# Validate environment
python scripts/quickstart.py

# Check logs
cat logs/pipeline.log
cat logs/runtime_metrics.txt
```

**Issue:** Frontend shows "Failed to load model"

```bash
# Ensure training phase completed
python scripts/run_training.py

# Verify models exist
ls -lh models_output/
```

**Issue:** MongoDB connection refused

```bash
# Start MongoDB
sudo service mongod start

# Or enable auto-start (Ubuntu)
sudo systemctl enable mongod
```

**Issue:** Memory errors during training

```bash
# Reduce Spark memory in src/config/settings.py
# Key settings:
#   driver_memory: 2g (was 4g)
#   executor_memory: 2g (was 4g)
#   shuffle_partitions: 50 (was 100)

# Or reduce RF parameters:
#   numTrees: 10 (was 25)
#   maxDepth: 5 (was 10)
```

---

## Verification & Testing

### Quick System Check (30 seconds)

```bash
python verify_system.py
```

Validates:
- ✓ Environment (PySpark, PyMongo, Streamlit)
- ✓ Models load and inference works
- ✓ MongoDB has data (53K+ records)
- ✓ Predictions return valid classes (0-37)

**Result:** 6/6 checks passing = system ready

### Unit Tests

```bash
python tests/test_components.py      # Component validation
python tests/test_pipeline_simple.py # Pipeline smoke test
```

### Manual Frontend Testing

1. Launch frontend: `./launch_frontend.sh`
2. Find a test image: `find data/plantvillage_no_background/Tomato___healthy -name "*.jpg" | head -1`
3. Upload to UI
4. Select model (try both Logistic Regression and Random Forest)
5. Click "Make Prediction"
6. Check results:
   - Prediction should be Class 37 or nearby
   - Confidence should be 50%+ for correct image

---

## Model Performance

### Current Accuracy

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 23.21% | 0.2392 | 0.2321 | 0.2276 |
| Random Forest | **27.21%** | 0.2458 | 0.2721 | 0.2475 |

**Baseline (random guessing):** 2.63% (1 out of 38 classes)

### Why Accuracy is Moderate

✓ **Models are learning:** 8-10x better than random

✗ **Absolute accuracy is low due to:**
- 64×64 grayscale images (loses color/detail information)
- 38 classes (very difficult to distinguish)
- No CNN allowed (assignment constraint)
- Limited feature extraction (pixel values only)

This performance is **normal and expected** given constraints. Production deployment would require:
- Color images
- Higher resolution (256×256+)
- CNN architecture (forbidden in assignment)
- More sophisticated feature engineering

---

## Project Structure

```
Assignment_04/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── launch_frontend.sh                 # Streamlit launcher
├── verify_system.py                   # System validation script
├── VERIFICATION_GUIDE.md              # Testing procedures
│
├── data/
│   └── plantvillage_no_background/    # 50K+ classified plant images
│       ├── Apple___Apple_scab/
│       ├── Tomato___healthy/
│       ├── Tomato___Late_blight/
│       └── ... (36 more classes)
│
├── scripts/
│   ├── run_pipeline.py                # Main orchestrator (all phases)
│   ├── run_training.py                # Phase 4 only
│   ├── run_feature_engineering.py     # Phase 2 only
│   ├── prepare_deliverables.py        # Export submission package
│   └── quickstart.py                  # Setup validation
│
├── src/
│   ├── config/settings.py             # Global configuration
│   ├── frontend/app.py                # Streamlit prediction UI
│   ├── pipelines/
│   │   ├── ingestion.py               # Phase 1: Image loading
│   │   ├── feature_engineering.py     # Phase 2: Feature extraction
│   │   ├── data_processing.py         # Phase 3: Scaling & splitting
│   │   └── training.py                # Phase 4: Model training
│   └── utils/
│       ├── spark_manager.py           # Spark session lifecycle
│       ├── mongo_manager.py           # MongoDB operations
│       ├── image_processor.py         # Image preprocessing
│       ├── logger.py                  # Logging setup
│       └── progress_tracker.py        # Checkpoint management
│
├── tests/
│   ├── test_components.py             # Unit tests
│   └── test_pipeline_simple.py        # Integration tests
│
├── logs/
│   ├── pipeline.log                   # Execution log
│   ├── pipeline_progress.json         # Checkpoint state
│   ├── runtime_metrics.txt            # Timing data
│   └── model_comparison_report.txt    # Training metrics
│
├── models_output/
│   ├── logistic_regression_TIMESTAMP/ # Trained LR model
│   └── random_forest_TIMESTAMP/       # Trained RF model
│
├── parquet/
│   ├── images_metadata/               # Image info (Parquet)
│   ├── feature_vectors/               # Extracted features
│   ├── train_data/                    # Training set
│   └── test_data/                     # Test set
│
└── deliverables/
    ├── code/                          # Source code snapshot
    ├── models/                        # Latest trained models
    ├── logs/                          # Training metrics & reports
    └── report/                        # Architecture & challenges
```

---

## Implementation Details

### Data Flow

```
Raw Images
    ↓
Spark binaryFile (recursive load)
    ↓
Extract path + label + size
    ↓
Store in MongoDB + Parquet
    ↓
Feature Engineering:
  - Grayscale conversion (PIL)
  - Resize to 64×64
  - Flatten to 4096-dim vector
    ↓
Store features in MongoDB + Parquet
    ↓
Data Processing:
  - Load features from Parquet
  - Class distribution analysis
  - 80/20 train/test split
  - StandardScaler (0 mean, unit variance)
    ↓
Training:
  - StringIndexer(label) → encoded labels
  - Logistic Regression (linear)
  - Random Forest (tree ensemble)
    ↓
Evaluation:
  - MulticlassClassificationEvaluator
  - Confusion matrix per class
    ↓
Save models + metadata to MongoDB
    ↓
Streamlit Frontend:
  - Upload image
  - Extract features
  - Load model
  - Predict + show probabilities
```

### Key Design Decisions

**Modular Architecture:**
- Each phase independent and resumable
- Separation of concerns (config, utils, pipelines, frontend)
- Checkpointing at phase level

**Determinism:**
- Fixed random seed in configuration
- Reproducible train/test splits
- Deterministic feature extraction

**Operational Resilience:**
- Checkpoint-based resume capability
- SIGTERM/SIGINT graceful shutdown
- Phase status tracking (pending/in_progress/completed/failed)

**Storage Strategy:**
- MongoDB for operational records and metadata
- Parquet for efficient Spark reloads
- Models saved as Spark ML objects

### Configuration

Main file: `src/config/settings.py`

Key parameters:
- Dataset path and image size
- MongoDB URI/database/collections
- Train/test split ratio (0.8)
- Spark memory and partition counts
- Model hyperparameters (LR, RF)

Override sample size via environment:
```bash
SAMPLE_SIZE=1000 python scripts/run_pipeline.py  # Use only 1K images
```

---

## 38 Plant Disease Classes

Classes 0-37 represent all plant-disease combinations:

- **Classes 0-3:** Apple (scab, black_rot, cedar_rust, healthy)
- **Class 4:** Blueberry (healthy)
- **Classes 5-6:** Cherry (powdery_mildew, healthy)
- **Classes 7-10:** Corn (leaf_spot, rust, northern_blight, healthy)
- **Classes 11-14:** Grape (black_rot, esca, leaf_blight, healthy)
- **Class 15:** Orange (citrus_greening)
- **Classes 16-17:** Peach (bacterial_spot, healthy)
- **Classes 18-19:** Pepper (bacterial_spot, healthy)
- **Classes 20-22:** Potato (early_blight, late_blight, healthy)
- **Class 23:** Raspberry (healthy)
- **Class 24:** Soybean (healthy)
- **Class 25:** Squash (powdery_mildew)
- **Classes 26-27:** Strawberry (leaf_scorch, healthy)
- **Classes 28-37:** Tomato (bacterial_spot, early_blight, late_blight, leaf_mold, septoria, spider_mites, target_spot, yellow_curl, mosaic, healthy)

**Prediction Example:**
- Input: Tomato leaf image
- Output: Class 30 (Tomato Late Blight) with 85% confidence
- Interpretation: Model predicts the leaf has late blight disease

---

## Commands Reference

```bash
# Setup
source venv/bin/activate
python scripts/quickstart.py
sudo service mongod start

# Full pipeline (resume from checkpoint)
python scripts/run_pipeline.py

# Check status
cat logs/pipeline_progress.json

# Monitor in real-time
tail -f logs/pipeline.log
grep "\[PROGRESS\]" logs/pipeline.log

# Train only (skip phases 1-3)
python scripts/run_training.py

# Frontend prediction
./launch_frontend.sh
# Open http://localhost:8501

# System verification
python verify_system.py

# Tests
python tests/test_components.py
python tests/test_pipeline_simple.py

# Clean full reset
rm -f logs/pipeline_progress.json
rm -rf parquet/* models_output/*
mongosh --quiet --eval 'db.getSiblingDB("plant_disease_db").dropDatabase()'
python scripts/run_pipeline.py
```

---

## Dependencies

See `requirements.txt`:
- PySpark 3.5.0
- PyMongo 4.16.0
- NumPy, Pandas, Pillow
- Streamlit 1.55.0
- scikit-learn 1.3.2
- python-dotenv

---

## Deliverables

**In `deliverables/` folder:**
- `code/` - Complete source code snapshot
- `models/` - Two latest trained models (LR, RF)
- `logs/` - Training metrics and reports
- `report/` - Architecture and optimization documentation

**Size:** <3MB (optimized for submission)

---

## Support

For detailed testing procedures: see `VERIFICATION_GUIDE.md`

For architecture details: see `deliverables/report/PROJECT_REPORT.md`

For dataset information: [PlantVillage Dataset](https://plantvillage.psu.edu/)

