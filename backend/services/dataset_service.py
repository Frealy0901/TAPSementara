"""FCIP Dataset & Staging Service.

Handles loading reference data (accounts, customers, devices, merchants),
scoring and integrating uploaded datasets with Random Forest pipelines,
staging uploads registry, and synthetic dummy data generation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
import pandas as pd

from backend.aml.random_forest import (
    FEATURES,
    NUMERIC,
    CATEGORICAL,
    compute_risk_level,
    prepare_aml_features,
)
from backend.config.paths import (
    DATASET_DIR,
    STAGING_DIR,
    REGISTRY_PATH,
    SCORED_PATH,
    ACCOUNT_FILE,
    CUSTOMER_FILE,
    DEVICE_FILE,
    MERCHANT_FILE,
    PROJECT_ROOT,
)
from backend.services.ml_service import get_model, get_models, load_scored
from backend.utils.db import get_db_cursor

_REF_DATA: Optional[Dict[str, pd.DataFrame]] = None

ALLOWED_LABELS = {"NORMAL", "SUSPICIOUS", "EDGE_CASE", "FRAUD", "AML", "HIGH_RISK", "LOW_RISK"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def get_ref_data() -> Dict[str, pd.DataFrame]:
    """Loads and caches reference tables: accounts, customers, devices, and merchants."""
    global _REF_DATA
    if _REF_DATA is not None:
        return _REF_DATA

    ref: Dict[str, pd.DataFrame] = {}
    try:
        acc = pd.read_csv(ACCOUNT_FILE, low_memory=False) if ACCOUNT_FILE.exists() else pd.DataFrame()
        cust = pd.read_csv(CUSTOMER_FILE, low_memory=False) if CUSTOMER_FILE.exists() else pd.DataFrame()
        dev = pd.read_csv(DEVICE_FILE, low_memory=False) if DEVICE_FILE.exists() else pd.DataFrame()
        mer = pd.read_csv(MERCHANT_FILE, low_memory=False) if MERCHANT_FILE.exists() else pd.DataFrame()

        for frame, cols in [
            (acc, ["account_id", "customer_id"]),
            (cust, ["customer_id"]),
            (dev, ["device_id"]),
            (mer, ["merchant_id"]),
        ]:
            for col in cols:
                if col in frame.columns:
                    frame[col] = frame[col].astype("string").str.strip()

        ref["accounts"] = acc
        ref["customers"] = cust
        ref["devices"] = dev
        ref["merchants"] = mer
    except Exception as exc:
        print(f"Warning: Gagal memuat tabel referensi FCIP: {exc}")
        ref = {
            "accounts": pd.DataFrame(),
            "customers": pd.DataFrame(),
            "devices": pd.DataFrame(),
            "merchants": pd.DataFrame(),
        }

    _REF_DATA = ref
    return _REF_DATA


def read_registry() -> List[Dict[str, Any]]:
    """Read dataset registry json."""
    if not REGISTRY_PATH.exists():
        return []
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def write_registry(rows: List[Dict[str, Any]]) -> None:
    """Save dataset registry to json."""
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def update_dataset_registry(dataset_id: str, **updates: Any) -> None:
    """Update fields for a specific dataset ID in the registry."""
    registry = read_registry()
    for item in registry:
        if item.get("dataset_id") == dataset_id:
            item.update(updates)
            break
    write_registry(registry)


def score_and_integrate_dataset(
    upload_df: pd.DataFrame,
    dataset_id: Optional[str] = None,
    dataset_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Processes features, predicts risk with Random Forest, and prepends to the scored dataset."""
    model, load_error, aml_model, _ = get_models()
    if model is None and aml_model is None:
        raise ValueError(load_error or "Model Random Forest belum dimuat atau belum siap.")

    upload = upload_df.copy()
    upload.columns = [str(c).strip() for c in upload.columns]

    if "transaction_id" not in upload.columns or upload["transaction_id"].isna().all():
        upload["transaction_id"] = [f"TX-UPLOAD-{uuid.uuid4().hex[:8].upper()}" for _ in range(len(upload))]
    else:
        upload["transaction_id"] = upload["transaction_id"].astype(str).str.strip()

    if "account_id" not in upload.columns:
        upload["account_id"] = "ACC-UNKNOWN"
    else:
        upload["account_id"] = upload["account_id"].astype(str).str.strip()

    if "merchant_id" not in upload.columns:
        upload["merchant_id"] = "MER-DEFAULT"
    else:
        upload["merchant_id"] = upload["merchant_id"].astype(str).str.strip()

    if "device_id" not in upload.columns:
        upload["device_id"] = "DEV-DEFAULT"
    else:
        upload["device_id"] = upload["device_id"].astype(str).str.strip()

    time_col = None
    for candidate in ["value_datetime_utc", "transaction_time", "transaction_timestamp", "created_at"]:
        if candidate in upload.columns:
            time_col = candidate
            break

    if time_col:
        upload["_tx_time"] = pd.to_datetime(upload[time_col], errors="coerce", utc=True).dt.tz_convert(None)
    else:
        upload["_tx_time"] = pd.NaT

    upload["_tx_time"] = upload["_tx_time"].fillna(datetime.now(timezone.utc).replace(tzinfo=None))

    amt_col = None
    for candidate in ["amount_idr", "amount", "amount_original"]:
        if candidate in upload.columns:
            amt_col = candidate
            break

    if amt_col:
        upload["amount_idr"] = pd.to_numeric(upload[amt_col], errors="coerce").fillna(0.0)
    else:
        upload["amount_idr"] = 0.0

    upload["fx_rate_reference"] = pd.to_numeric(upload.get("fx_rate_reference", 1.0), errors="coerce").fillna(1.0)
    upload["hour"] = upload["_tx_time"].dt.hour.fillna(12).astype(int)
    upload["day_of_week"] = upload["_tx_time"].dt.dayofweek.fillna(0).astype(int)
    upload["log_amount_idr"] = np.log1p(upload["amount_idr"].clip(lower=0))

    already_has_features = all(f in upload.columns for f in FEATURES)
    if already_has_features:
        feat_df = upload.copy()
    else:
        ref = get_ref_data()
        accounts = ref.get("accounts", pd.DataFrame())
        customers = ref.get("customers", pd.DataFrame())
        devices = ref.get("devices", pd.DataFrame())
        merchants = ref.get("merchants", pd.DataFrame())

        acct_cols = ["account_id", "customer_id", "owner_type", "account_type", "currency", "opened_date"]
        tx = upload.merge(
            accounts[[c for c in acct_cols if c in accounts.columns]],
            on="account_id",
            how="left",
            suffixes=("", "_account"),
        )
        cust_cols = [
            "customer_id", "occupation", "income_band", "nationality",
            "kyc_status", "customer_status", "kyc_completeness_score", "onboarding_date"
        ]
        tx = tx.merge(
            customers[[c for c in cust_cols if c in customers.columns]],
            on="customer_id",
            how="left",
            suffixes=("", "_customer"),
        )
        tx = tx.merge(devices, on="device_id", how="left", suffixes=("", "_device"))
        tx = tx.merge(merchants, on="merchant_id", how="left", suffixes=("", "_merchant"))

        opened = pd.to_datetime(tx.get("opened_date"), errors="coerce")
        onboarding = pd.to_datetime(tx.get("onboarding_date"), errors="coerce")
        first_seen = pd.to_datetime(tx.get("first_seen"), errors="coerce", utc=True).dt.tz_convert(None)
        merchant_onboarded = pd.to_datetime(tx.get("onboarded_date"), errors="coerce")

        tx["account_age_days"] = (tx["_tx_time"] - opened).dt.total_seconds() / 86400.0
        tx["customer_tenure_days"] = (tx["_tx_time"] - onboarding).dt.total_seconds() / 86400.0
        tx["customer_kyc_completeness_score"] = pd.to_numeric(tx.get("kyc_completeness_score"), errors="coerce")
        tx["device_age_days"] = (tx["_tx_time"] - first_seen).dt.total_seconds() / 86400.0
        tx["merchant_age_days"] = (tx["_tx_time"] - merchant_onboarded).dt.total_seconds() / 86400.0
        tx["merchant_outlet_count"] = pd.to_numeric(tx.get("outlet_count"), errors="coerce")
        tx["customer_record_available_at_tx"] = ((onboarding.notna()) & (onboarding <= tx["_tx_time"])).astype(float)
        tx["device_seen_before_tx"] = ((first_seen.notna()) & (first_seen <= tx["_tx_time"])).astype(float)
        tx["merchant_opened_before_tx"] = ((merchant_onboarded.notna()) & (merchant_onboarded <= tx["_tx_time"])).astype(float)

        for h in [
            "prior_tx_count_1h", "prior_tx_count_24h", "prior_amount_idr_1h",
            "prior_amount_idr_24h", "prior_in_amount_idr_24h", "prior_out_amount_idr_24h",
            "minutes_since_previous_tx"
        ]:
            if h not in tx.columns:
                tx[h] = 0.0

        mapping = {
            "direction": "direction", "currency_original": "currency_original", "channel": "channel",
            "transaction_type": "transaction_type", "counterparty_country": "counterparty_country",
            "source_system_code": "source_system_code", "account_type": "account_type",
            "account_currency": "currency", "account_owner_type": "owner_type",
            "customer_occupation": "occupation", "customer_income_band": "income_band",
            "customer_nationality": "nationality", "customer_kyc_status": "kyc_status",
            "customer_status": "customer_status", "device_type": "device_type",
            "device_os_family": "os_family", "device_app_version": "app_version",
            "device_is_emulator_flag": "is_emulator_flag", "device_is_rooted_flag": "is_rooted_flag",
            "device_specificity_flag": "specificity_flag", "merchant_mcc": "mcc",
            "merchant_mcc_description": "mcc_description",
            "merchant_volume_band": "declared_expected_volume_band",
            "merchant_ticket_band": "declared_expected_ticket_band",
            "merchant_operating_hours": "operating_hours_declared",
            "merchant_mcc_flag": "mcc_flag",
        }
        for feat, src in mapping.items():
            if feat not in tx.columns:
                tx[feat] = tx[src] if src in tx.columns else np.nan

        feat_df = tx

    for col in NUMERIC:
        feat_df[col] = pd.to_numeric(feat_df.get(col), errors="coerce")
    for col in CATEGORICAL:
        if col in feat_df.columns:
            feat_df[col] = feat_df[col].where(feat_df[col].notna(), np.nan)
        else:
            feat_df[col] = np.nan

    if aml_model is not None:
        aml_X = prepare_aml_features(upload)
        aml_classes = list(aml_model.classes_)
        aml_susp_idx = aml_classes.index(1) if 1 in aml_classes else aml_classes.index(np.int64(1))
        probabilities = aml_model.predict_proba(aml_X)[:, aml_susp_idx]
    else:
        classes = list(model.classes_)
        suspicious_idx = classes.index(1) if 1 in classes else classes.index(np.int64(1))
        probabilities = model.predict_proba(feat_df[FEATURES])[:, suspicious_idx]

    direction_val = upload.get("direction", "OUT").fillna("OUT").astype(str)
    tx_type_val = upload.get("transaction_type", "TRANSFER").fillna("TRANSFER").astype(str)
    channel_val = upload.get("channel", "MOBILE_APP").fillna("MOBILE_APP").astype(str)
    source_label_val = upload.get("scenario_label", upload.get("source_label", "NEW_UPLOAD")).fillna("NEW_UPLOAD").astype(str)
    pattern_val = upload.get("synthetic_pattern", "BATCH_UPLOAD").fillna("BATCH_UPLOAD").astype(str)

    cur_time_iso = datetime.now(timezone.utc).isoformat()
    new_scored = pd.DataFrame({
        "transaction_id": upload["transaction_id"].astype(str),
        "account_id": upload["account_id"].astype(str),
        "merchant_id": upload["merchant_id"].astype(str),
        "device_id": upload["device_id"].astype("string"),
        "transaction_time": upload["_tx_time"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "amount_idr": upload["amount_idr"],
        "direction": direction_val,
        "transaction_type": tx_type_val,
        "channel": channel_val,
        "source_label": source_label_val,
        "synthetic_pattern": pattern_val,
        "risk_score": probabilities,
        "risk_percent": np.round(probabilities * 100, 2),
        "risk_level": [compute_risk_level(s) for s in probabilities],
        "prediction": np.where(probabilities >= 0.5, "SUSPICIOUS", "NORMAL"),
        "is_edge_case": source_label_val.str.upper().eq("EDGE_CASE"),
        "is_heldout_test_period": False,
        "is_uploaded": True,
        "is_latest": True,
        "dataset_id": dataset_id or uuid.uuid4().hex[:12],
        "dataset_name": dataset_name or "Batch Upload Terkini",
        "uploaded_at": cur_time_iso,
    })

    # Prepend new rows so they immediately appear at top of stream
    try:
        existing_df = load_scored()
        if "is_latest" in existing_df.columns:
            existing_df["is_latest"] = False
        combined = pd.concat([new_scored, existing_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["transaction_id"], keep="first")
        combined.to_csv(SCORED_PATH, index=False)
        load_scored(force_reload=True)
    except Exception as exc:
        print(f"Warning: Failed to persist to {SCORED_PATH}: {exc}")

    susp_mask = new_scored["prediction"] == "SUSPICIOUS"
    stats = {
        "total_rows": int(len(new_scored)),
        "predicted_suspicious": int(susp_mask.sum()),
        "predicted_normal": int((new_scored["prediction"] == "NORMAL").sum()),
        "high_risk": int((new_scored["risk_score"] >= 0.8).sum()),
        "medium_risk": int(((new_scored["risk_score"] >= 0.5) & (new_scored["risk_score"] < 0.8)).sum()),
        "low_risk": int((new_scored["risk_score"] < 0.5).sum()),
        "accounts_with_alerts": int(new_scored.loc[susp_mask, "account_id"].nunique()) if "account_id" in new_scored else int(susp_mask.sum()),
    }
    return new_scored, stats


def process_staged_dataset(dataset_id: str) -> Dict[str, Any]:
    """Execute processor script in separate process if available."""
    processor_path = PROJECT_ROOT / "fcip_upload_processor.py"
    if not processor_path.exists():
        processor_path = PROJECT_ROOT / "scripts" / "fcip_upload_processor.py"
    if not processor_path.exists():
        return {"ok": False, "error": "Processor script tidak ditemukan"}

    try:
        completed = subprocess.run(
            [sys.executable, str(processor_path), dataset_id, "--commit"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        return {
            "ok": completed.returncode == 0,
            "return_code": completed.returncode,
            "output": (completed.stdout or "").strip()[-12000:],
            "error": (completed.stderr or "").strip()[-6000:] if completed.returncode != 0 else None,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Pemrosesan melebihi batas 15 menit."}
    except Exception as exc:
        return {"ok": False, "error": f"Gagal menjalankan processor: {type(exc).__name__}: {exc}"}


def generate_dummy_batch() -> List[Dict[str, Any]]:
    """Generates synthetic transactions with valid foreign keys for end-to-end testing."""
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now_iso = datetime.now(timezone.utc).isoformat()

    return [
        {
            'transaction_id': f'TXN-BATCH-{batch_id}-001',
            'source_transaction_reference': f'REF-AML-{batch_id}-001',
            'idempotency_key': f'IDEM-{batch_id}-001',
            'source_system_code': 'PAYMENT_GATEWAY',
            'account_id': 'ACC-000101',
            'entity_id': 'ENT-000101',
            'counterparty_id': 'CP-000101',
            'merchant_id': 'MER-000010',
            'device_id': 'DEV-000010',
            'direction': 'OUT',
            'amount_original': 450000000.0,
            'currency_original': 'IDR',
            'amount_idr': 450000000.0,
            'fx_rate_reference': 1.0,
            'value_datetime_utc': now_iso,
            'business_date': date_str,
            'channel': 'WEB_PORTAL',
            'transaction_type': 'TRANSFER',
            'counterparty_country': 'SG',
            'ip_address': '103.20.10.1',
            'status_from_source': 'SUCCESS',
            'batch_id': f'BATCH-{batch_id}',
            'late_arrival_flag': False,
            'lag_days': 0,
            'created_at': now_iso,
            'synthetic_pattern': 'STRUCTURING',
            'scenario_label': 'SUSPICIOUS'
        },
        {
            'transaction_id': f'TXN-BATCH-{batch_id}-002',
            'source_transaction_reference': f'REF-AML-{batch_id}-002',
            'idempotency_key': f'IDEM-{batch_id}-002',
            'source_system_code': 'WALLET_CORE',
            'account_id': 'ACC-000102',
            'entity_id': 'ENT-000102',
            'counterparty_id': 'CP-000102',
            'merchant_id': 'MER-000011',
            'device_id': 'DEV-000011',
            'direction': 'OUT',
            'amount_original': 250000.0,
            'currency_original': 'IDR',
            'amount_idr': 250000.0,
            'fx_rate_reference': 1.0,
            'value_datetime_utc': now_iso,
            'business_date': date_str,
            'channel': 'MOBILE_APP',
            'transaction_type': 'QRIS',
            'counterparty_country': 'ID',
            'ip_address': '182.253.10.22',
            'status_from_source': 'SUCCESS',
            'batch_id': f'BATCH-{batch_id}',
            'late_arrival_flag': False,
            'lag_days': 0,
            'created_at': now_iso,
            'synthetic_pattern': 'NORMAL_RETAIL',
            'scenario_label': 'NORMAL'
        },
        {
            'transaction_id': f'TXN-BATCH-{batch_id}-003',
            'source_transaction_reference': f'REF-AML-{batch_id}-003',
            'idempotency_key': f'IDEM-{batch_id}-003',
            'source_system_code': 'CARD_SWITCH',
            'account_id': 'ACC-000103',
            'entity_id': 'ENT-000103',
            'counterparty_id': 'CP-000103',
            'merchant_id': 'MER-000012',
            'device_id': 'DEV-000012',
            'direction': 'OUT',
            'amount_original': 95000000.0,
            'currency_original': 'IDR',
            'amount_idr': 95000000.0,
            'fx_rate_reference': 1.0,
            'value_datetime_utc': now_iso,
            'business_date': date_str,
            'channel': 'ATM',
            'transaction_type': 'WITHDRAWAL',
            'counterparty_country': 'ID',
            'ip_address': '10.0.12.5',
            'status_from_source': 'SUCCESS',
            'batch_id': f'BATCH-{batch_id}',
            'late_arrival_flag': False,
            'lag_days': 0,
            'created_at': now_iso,
            'synthetic_pattern': 'RAPID_MOVEMENT',
            'scenario_label': 'SUSPICIOUS'
        }
    ]
