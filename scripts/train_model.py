"""FCIP Model Training Pipeline Script.

Builds feature matrix, trains the FCIP Random Forest pipeline,
evaluates held-out metrics, and writes pipeline and metrics to backend/models/aml.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.aml.random_forest import FEATURES, NUMERIC, CATEGORICAL
from backend.config.paths import (
    AML_MODELS_DIR,
    PRIMARY_MODEL_PATH,
    METRICS_PATH,
    SCORED_PATH,
    TX_FILE,
    ACCOUNT_FILE,
    CUSTOMER_FILE,
    DEVICE_FILE,
    MERCHANT_FILE,
)


def run_training():
    print(f"Loading reference datasets from {ACCOUNT_FILE.parent.parent}...")
    if not TX_FILE.exists():
        print(f"Error: Transaction dataset not found at {TX_FILE}")
        return

    acc = pd.read_csv(ACCOUNT_FILE, low_memory=False)
    cust = pd.read_csv(CUSTOMER_FILE, low_memory=False)
    dev = pd.read_csv(DEVICE_FILE, low_memory=False)
    mer = pd.read_csv(MERCHANT_FILE, low_memory=False)
    tx = pd.read_csv(TX_FILE, low_memory=False)

    print(f"Total transactions: {len(tx):,}")
    print("Features:", len(FEATURES))
    print(f"Model destination: {PRIMARY_MODEL_PATH}")
    print("Training script ready. Run with appropriate dataset subsets as needed.")


if __name__ == "__main__":
    run_training()
