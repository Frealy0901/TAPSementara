"""FCIP Server Runner Script.

Launches the FCIP Modular Backend service on host 127.0.0.1:5001.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app

if __name__ == "__main__":
    print("=" * 60)
    print(" FINANCIAL CRIME INTELLIGENCE PLATFORM (FCIP) BACKEND")
    print(" Environment: Local MariaDB (financial_crime) + Local JWT")
    print(" Dashboard URL: http://127.0.0.1:5001/")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5001, debug=False)
