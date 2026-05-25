#!/bin/bash
# Launch script for Streamlit frontend with PySpark 3.5.0

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate venv
source venv/bin/activate

# Launch Streamlit
streamlit run src/frontend/app.py
