"""Model configuration, feedback retraining, and join provenance."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.aml.random_forest import FEATURES
from backend.config.paths import (
    AML_MODELS_DIR,
    FRAUD_MODELS_DIR,
    MODELS_DIR,
    PRIMARY_MODEL_PATH,
    FRAUD_MODEL_PATH,
)
from backend.services.model_training import SUPPORTED_ALGORITHMS
from backend.services.training_data import (
    add_history_features,
    describe_join_provenance,
    fetch_reference_tables_from_db,
)
from backend.utils.db import fetch_rows_by_ids, get_db_cursor

MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
DISPOSITION_LABELS = {
    "false positive": "NORMAL",
    "confirmed crime": "SUSPICIOUS",
    "sar/str filed": "SUSPICIOUS",
}


def validate_model_config(
    model_type: str,
    algorithm: str,
    parameters: dict | None,
    artifact_suffix: str,
) -> dict[str, Any]:
    model_type = str(model_type or "").strip().lower()
    algorithm = str(algorithm or "").strip().lower()
    if model_type not in ("aml", "fraud"):
        raise ValueError("model_type harus aml atau fraud")
    if not algorithm:
        raise ValueError("algorithm wajib diisi")
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Algoritma tidak didukung: {algorithm}")
    if not isinstance(parameters, dict):
        raise ValueError("parameters harus berupa objek JSON")
    suffix = str(artifact_suffix or "").strip()
    if not re.fullmatch(r"_?[A-Za-z0-9_-]+", suffix):
        raise ValueError("artifact_suffix tidak valid")
    if not suffix.startswith("_"):
        suffix = "_" + suffix
    return {
        "model_type": model_type,
        "algorithm": algorithm,
        "parameters": parameters,
        "artifact_suffix": suffix,
    }


def load_model_config(model_type: str) -> tuple[dict[str, Any], str]:
    model_type = str(model_type or "").strip().lower()
    if model_type not in ("aml", "fraud"):
        raise ValueError("model_type harus aml atau fraud")
    try:
        with get_db_cursor(commit=False) as cursor:
            cursor.execute(
                """
                SELECT algorithm, artifact_suffix, parameters
                FROM public.model_configurations
                WHERE model_type = %s AND active = TRUE
                """,
                (model_type,),
            )
            row = cursor.fetchone()
    except Exception:
        row = None
    if row:
        return {
            "model_type": model_type,
            "algorithm": str(row["algorithm"]),
            "artifact_suffix": str(row["artifact_suffix"]),
            "parameters": dict(row.get("parameters") or {}),
        }, "supabase"

    if MODEL_CONFIG_PATH.exists():
        try:
            configs = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
            if model_type in configs:
                config = dict(configs[model_type])
                config["model_type"] = model_type
                return config, "local"
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "model_type": model_type,
        "algorithm": "random_forest",
        "artifact_suffix": "_v3",
        "parameters": {
            "n_estimators": 150,
            "max_depth": 10,
            "min_samples_leaf": 4,
            "min_samples_split": 10,
            "class_weight": "balanced",
            "random_state": 42,
        },
    }, "default"


def save_model_config(config: dict[str, Any]) -> dict[str, Any]:
    config = validate_model_config(
        config.get("model_type"),
        config.get("algorithm"),
        config.get("parameters"),
        config.get("artifact_suffix"),
    )
    try:
        with get_db_cursor(commit=True) as cursor:
            cursor.execute(
                """
                INSERT INTO public.model_configurations
                    (model_type, algorithm, artifact_suffix, parameters, active)
                VALUES (%s, %s, %s, %s::jsonb, TRUE)
                ON CONFLICT (model_type) DO UPDATE SET
                    algorithm = EXCLUDED.algorithm,
                    artifact_suffix = EXCLUDED.artifact_suffix,
                    parameters = EXCLUDED.parameters,
                    active = TRUE,
                    updated_at = NOW()
                """,
                (
                    config["model_type"],
                    config["algorithm"],
                    config["artifact_suffix"],
                    json.dumps(config["parameters"]),
                ),
            )
    except Exception:
        # Local fallback keeps local demos usable when the migration is absent.
        pass

    configs = {}
    if MODEL_CONFIG_PATH.exists():
        try:
            configs = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            configs = {}
    configs[config["model_type"]] = {
        "algorithm": config["algorithm"],
        "artifact_suffix": config["artifact_suffix"],
        "parameters": config["parameters"],
    }
    MODEL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CONFIG_PATH.write_text(json.dumps(configs, indent=2), encoding="utf-8")
    return config


def resolve_model_artifact(model_type: str, config: dict[str, Any] | None = None) -> Path:
    model_type = str(model_type or "").lower()
    if config is None:
        config, _ = load_model_config(model_type)
    algorithm = config["algorithm"]
    suffix = config["artifact_suffix"]
    if model_type == "aml":
        if algorithm == "random_forest" and suffix == "_v3":
            return PRIMARY_MODEL_PATH
        return AML_MODELS_DIR / f"fcip_aml_{algorithm}_pipeline{suffix}.joblib"
    if algorithm == "random_forest" and suffix == "_v3":
        return FRAUD_MODEL_PATH
    if algorithm == "random_forest":
        return FRAUD_MODELS_DIR / f"fcip_fraud_isolation_forest_pipeline{suffix}.joblib"
    return FRAUD_MODELS_DIR / f"fcip_fraud_{algorithm}_pipeline{suffix}.joblib"


def resolve_metrics_artifact(model_type: str, config: dict[str, Any] | None = None) -> Path:
    model_type = str(model_type or "").lower()
    if config is None:
        config, _ = load_model_config(model_type)
    suffix = config["artifact_suffix"]
    if model_type == "aml":
        return AML_MODELS_DIR / f"fcip_model_metrics{suffix}.json"
    return FRAUD_MODELS_DIR / f"fcip_fraud_metrics{suffix}.json"


def get_join_provenance(dataset_name: str | None = None, max_rows: int = 100000) -> dict:
    return describe_join_provenance(dataset_name, max_rows)


def build_feedback_training_frame(model_type: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    model_type = str(model_type or "").lower()
    if not model_type:
        raise ValueError("model_type wajib")
    if model_type not in ("aml", "fraud"):
        raise ValueError("model_type harus aml atau fraud")

    with get_db_cursor(commit=False) as cursor:
        cursor.execute(
            """
            SELECT case_id, alert_id, related_alert_ids, disposition, status,
                   detection_type
            FROM public.investigations
            WHERE UPPER(COALESCE(status, '')) = 'CLOSED'
              AND LOWER(COALESCE(disposition, '')) IN
                  ('false positive', 'confirmed crime', 'sar/str filed')
            """
        )
        cases = [dict(row) for row in cursor.fetchall()]

        direct_alert_ids = [
            str(case.get("alert_id")).strip()
            for case in cases
            if case.get("alert_id")
        ]
        alert_rows = fetch_rows_by_ids(
            cursor,
            """
            SELECT alert_id, transaction_id, alert_type, detection_type
            FROM public.alerts
            WHERE alert_id IN ({placeholders})
            """,
            list(dict.fromkeys(direct_alert_ids)),
        )
        alert_map = {str(row["alert_id"]): dict(row) for row in alert_rows}

        transaction_labels: dict[str, set[str]] = {}
        matched_cases = 0
        matched_alerts = 0
        for case in cases:
            alert = alert_map.get(str(case.get("alert_id") or "").strip())
            if not alert:
                continue
            alert_type = str(alert.get("detection_type") or alert.get("alert_type") or "").lower()
            if alert_type != model_type:
                continue
            transaction_id = str(alert.get("transaction_id") or "").strip()
            label = DISPOSITION_LABELS.get(str(case.get("disposition") or "").strip().lower())
            if not transaction_id or label is None:
                continue
            transaction_labels.setdefault(transaction_id, set()).add(label)
            matched_alerts += 1
            matched_cases += 1

        ambiguous = sorted(tx for tx, labels in transaction_labels.items() if len(labels) != 1)
        transaction_labels = {
            tx: next(iter(labels))
            for tx, labels in transaction_labels.items()
            if len(labels) == 1
        }
        tx_rows = fetch_rows_by_ids(
            cursor,
            """
            SELECT *
            FROM public.transactions
            WHERE transaction_id IN ({placeholders})
            """,
            list(transaction_labels),
        )
        tx = pd.DataFrame(tx_rows)
        refs = fetch_reference_tables_from_db(tx, cur=cursor) if not tx.empty else {
            "accounts": pd.DataFrame(),
            "customers": pd.DataFrame(),
            "devices": pd.DataFrame(),
            "merchants": pd.DataFrame(),
        }

    frame = _enrich_feedback_transactions(tx, refs)
    label_column = "scenario_label" if model_type == "aml" else "fraud_label"
    if not frame.empty:
        frame[label_column] = frame["transaction_id"].astype(str).map(transaction_labels)

    counts = (
        frame[label_column].astype(str).str.upper().value_counts(dropna=False).to_dict()
        if not frame.empty
        else {}
    )
    summary = {
        "model_type": model_type,
        "closed_cases_considered": len(cases),
        "matched_cases": matched_cases,
        "matched_alerts": matched_alerts,
        "transaction_rows": len(frame),
        "ambiguous_transactions": len(ambiguous),
        "label_counts": counts,
        "label_mapping": {
            "False Positive": "NORMAL",
            "Confirmed Crime": "SUSPICIOUS",
            "SAR/STR Filed": "SUSPICIOUS",
        },
    }
    return frame, summary


def _enrich_feedback_transactions(tx: pd.DataFrame, refs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if tx.empty:
        return tx
    tx = tx.copy()
    accounts = refs["accounts"].copy()
    customers = refs["customers"].copy()
    devices = refs["devices"].copy()
    merchants = refs["merchants"].copy()

    tx["_tx_time"] = pd.to_datetime(tx["value_datetime_utc"], errors="coerce", utc=True).dt.tz_convert(None)
    tx["amount_idr"] = pd.to_numeric(tx["amount_idr"], errors="coerce").fillna(0)
    tx["fx_rate_reference"] = pd.to_numeric(tx["fx_rate_reference"], errors="coerce").fillna(1)
    tx["hour"] = tx["_tx_time"].dt.hour
    tx["day_of_week"] = tx["_tx_time"].dt.dayofweek
    tx["log_amount_idr"] = np.log1p(tx["amount_idr"].clip(lower=0))

    acct_cols = ["account_id", "customer_id", "owner_type", "account_type", "currency", "opened_date"]
    tx = tx.merge(accounts[[c for c in acct_cols if c in accounts.columns]], on="account_id", how="left")
    cust_cols = ["customer_id", "occupation", "income_band", "nationality", "kyc_status", "customer_status", "kyc_completeness_score", "onboarding_date"]
    tx = tx.merge(customers[[c for c in cust_cols if c in customers.columns]], on="customer_id", how="left")
    tx = tx.merge(devices, on="device_id", how="left", suffixes=("", "_device"))
    tx = tx.merge(merchants, on="merchant_id", how="left", suffixes=("", "_merchant"))
    tx = add_history_features(tx)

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
        "merchant_mcc_description": "mcc_description", "merchant_volume_band": "declared_expected_volume_band",
        "merchant_ticket_band": "declared_expected_ticket_band", "merchant_operating_hours": "operating_hours_declared",
        "merchant_mcc_flag": "mcc_flag",
    }
    for feature, source in mapping.items():
        tx[feature] = tx[source] if source in tx.columns else np.nan
    missing_features = [column for column in FEATURES if column not in tx.columns]
    for column in missing_features:
        tx[column] = np.nan
    return tx


def retrain_from_feedback(
    model_type: str,
    algorithm: str,
    parameters: dict,
    artifact_suffix: str,
) -> dict[str, Any]:
    config = validate_model_config(model_type, algorithm, parameters, artifact_suffix)
    frame, summary = build_feedback_training_frame(model_type)
    label_column = "scenario_label" if model_type == "aml" else "fraud_label"
    counts = frame[label_column].astype(str).str.upper().value_counts().to_dict() if not frame.empty else {}
    if set(counts) != {"NORMAL", "SUSPICIOUS"} or len(frame) < 30:
        raise ValueError(
            "Retraining diblokir: feedback harus memiliki label NORMAL dan SUSPICIOUS "
            "serta minimal 30 baris. Label ditemukan: "
            f"{counts}; baris: {len(frame)}"
        )

    if model_type == "aml":
        from backend.aml.train import train_aml_model
        metrics = train_aml_model(
            artifact_suffix=config["artifact_suffix"],
            algorithm=config["algorithm"],
            parameters=config["parameters"],
            training_frame=frame,
        )
    else:
        from backend.fraud.train import train_fraud_model
        metrics = train_fraud_model(
            artifact_suffix=config["artifact_suffix"],
            algorithm=config["algorithm"],
            parameters=config["parameters"],
            training_frame=frame,
        )
    save_model_config(config)
    return {
        "ok": True,
        "config": config,
        "feedback_summary": summary,
        "metrics": metrics,
        "artifact_path": str(resolve_model_artifact(model_type, config)),
    }
