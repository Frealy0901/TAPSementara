"""FCIP Server Runner Script.

Launches the integrated FCIP Flask application on host 127.0.0.1:5001,
matching the runtime server in ml-service/app_fcip_data_operations_integrated.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root and ml-service directory are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_SERVICE_DIR = PROJECT_ROOT / "ml-service"
for path_entry in (str(ML_SERVICE_DIR), str(PROJECT_ROOT)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from app_fcip_data_operations_integrated import app

if __name__ == "__main__":
    print("=" * 60)
    print(" FINANCIAL CRIME INTELLIGENCE PLATFORM (FCIP) BACKEND")
    print(" Environment: Local MariaDB (financial_crime) + Local JWT")
    print(" Dashboard URL: http://127.0.0.1:5001/")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5001, debug=False)
