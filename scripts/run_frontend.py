#!/usr/bin/env python3
"""
Streamlit Frontend Application Launcher

Starts the web interface for disease prediction.

Usage:
    python scripts/run_frontend.py
    
Or:
    streamlit run src/frontend/app.py
"""

import sys
import subprocess
from pathlib import Path


def main():
    """Launch Streamlit app."""
    project_root = Path(__file__).parent.parent
    app_file = project_root / "src" / "frontend" / "app.py"

    if not app_file.exists():
        print(f"Error: App file not found: {app_file}")
        return 1

    print(f"Launching Streamlit app: {app_file}")
    print("Access the app at: http://localhost:8501")
    print("Press Ctrl+C to stop\n")

    try:
        subprocess.run(
            ["streamlit", "run", str(app_file)],
            cwd=str(project_root),
        )
        return 0
    except KeyboardInterrupt:
        print("\nApp stopped")
        return 0
    except FileNotFoundError:
        print("Error: Streamlit not found. Install with: pip install streamlit")
        return 1
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
