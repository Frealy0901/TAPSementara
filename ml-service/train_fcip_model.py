"""Build features, train an FCIP Random Forest, evaluate it, and score FCIP rows.

Run from project root: python train_fcip_model.py
Input files are expected in ./data. Outputs are written to ./models and ./data.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
FEATURES = [
    "hour", "day_of_week", "log_amount_idr", "fx_rate_reference",
    "account_age_days", "customer_tenure_days", "customer_kyc_completeness_score",
    "device_age_days", "merchant_age_days", "merchant_outlet_count",
    "prior_tx_count_1h", "prior_tx_count_24h", "prior_amount_idr_1h",
    "prior_amount_idr_24h", "prior_in_amount_idr_24h", "prior_out_amount_idr_24h",
    "minutes_since_previous_tx", "customer_record_available_at_tx",
    "device_seen_before_tx", "merchant_opened_before_tx", "direction",
    "currency_original", "channel", "transaction_type", "counterparty_country",
    "source_system_code", "account_type", "account_currency", "account_owner_type",
    "customer_occupation", "customer_income_band", "customer_nationality",
    "customer_kyc_status", "customer_status", "device_type", "device_os_family",
    "device_app_version", "device_is_emulator_flag", "device_is_rooted_flag",
    "device_specificity_flag", "merchant_mcc", "merchant_mcc_description",
    "merchant_volume_band", "merchant_ticket_band", "merchant_operating_hours",
    "merchant_mcc_flag",
]
NUMERIC = FEATURES[:20]
CATEGORICAL = FEATURES[20:]
TX_FILE = "FCIP_Transaction_350000_FK_FIXED.csv"
ACCOUNT_FILE = "FCIP_E04_Account_Wallet_FINAL_15000.csv"
CUSTOMER_FILE = "customer_10000_fcip_synthetic.csv"
DEVICE_FILE = "FCIP_Device_10000_FINAL.csv"
MERCHANT_FILE = "merchant_2000_fcip_synthetic.csv"


def read_csv(name: str, required=True) -> pd.DataFrame:
    path = DATA / name
    if not path.exists():
        if required:
            raise FileNotFoundError(f"File tidak ditemukan: {path}")
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def days_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.total_seconds() / 86400.0


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior transaction history per account, never including current row."""
    df = df.sort_values(["_tx_time", "transaction_id"], kind="mergesort").copy()
    n = len(df)
    results = {k: np.full(n, np.nan, dtype=float) for k in [
        "prior_tx_count_1h", "prior_tx_count_24h", "prior_amount_idr_1h",
        "prior_amount_idr_24h", "prior_in_amount_idr_24h", "prior_out_amount_idr_24h",
        "minutes_since_previous_tx"]}
    # Use positional groups on the sorted dataframe for speed and deterministic history.
    positions = pd.Series(np.arange(n), index=df.index)
    for _, idx in df.groupby("account_id", sort=False, dropna=False).groups.items():
        pos = positions.loc[idx].to_numpy(dtype=int)
        times = df.loc[idx, "_tx_time"].astype("int64").to_numpy() / 1e9
        amounts = pd.to_numeric(df.loc[idx, "amount_idr"], errors="coerce").fillna(0).to_numpy(dtype=float)
        directions = df.loc[idx, "direction"].astype(str).str.upper().to_numpy()
        prefix_all = np.concatenate(([0.0], np.cumsum(amounts)))
        prefix_in = np.concatenate(([0.0], np.cumsum(np.where(directions == "IN", amounts, 0.0))))
        prefix_out = np.concatenate(([0.0], np.cumsum(np.where(directions == "OUT", amounts, 0.0))))
        for j, t in enumerate(times):
            left1 = int(np.searchsorted(times, t - 3600, side="left"))
            left24 = int(np.searchsorted(times, t - 86400, side="left"))
            # j bounds history to rows before current; same-timestamp rows are excluded.
            results["prior_tx_count_1h"][pos[j]] = max(0, j - left1)
            results["prior_tx_count_24h"][pos[j]] = max(0, j - left24)
            results["prior_amount_idr_1h"][pos[j]] = prefix_all[j] - prefix_all[left1]
            results["prior_amount_idr_24h"][pos[j]] = prefix_all[j] - prefix_all[left24]
            results["prior_in_amount_idr_24h"][pos[j]] = prefix_in[j] - prefix_in[left24]
            results["prior_out_amount_idr_24h"][pos[j]] = prefix_out[j] - prefix_out[left24]
            if j > 0:
                results["minutes_since_previous_tx"][pos[j]] = max(0.0, (t - times[j - 1]) / 60.0)
    for col, vals in results.items():
        df[col] = vals
    return df


def build_fcip_features() -> pd.DataFrame:
    tx = read_csv(TX_FILE)
    accounts = read_csv(ACCOUNT_FILE)
    customers = read_csv(CUSTOMER_FILE)
    devices = read_csv(DEVICE_FILE)
    merchants = read_csv(MERCHANT_FILE)

    # Normalize join keys to strings, retaining missing keys as missing.
    for frame, cols in [
        (tx, ["account_id", "device_id", "merchant_id"]),
        (accounts, ["account_id", "customer_id"]),
        (customers, ["customer_id"]),
        (devices, ["device_id"]),
        (merchants, ["merchant_id"]),
    ]:
        for col in cols:
            if col in frame.columns:
                frame[col] = frame[col].astype("string").str.strip()

    tx["_tx_time"] = pd.to_datetime(tx["value_datetime_utc"], errors="coerce", utc=True).dt.tz_convert(None)
    tx["amount_idr"] = pd.to_numeric(tx["amount_idr"], errors="coerce")
    tx["fx_rate_reference"] = pd.to_numeric(tx["fx_rate_reference"], errors="coerce")
    tx["hour"] = tx["_tx_time"].dt.hour
    tx["day_of_week"] = tx["_tx_time"].dt.dayofweek
    tx["log_amount_idr"] = np.log1p(tx["amount_idr"].clip(lower=0))

    # Join account/customer/device/merchant reference tables.
    acct_cols = ["account_id", "customer_id", "owner_type", "account_type", "currency", "opened_date"]
    tx = tx.merge(accounts[[c for c in acct_cols if c in accounts.columns]], on="account_id", how="left", suffixes=("", "_account"), validate="many_to_one")
    cust_cols = ["customer_id", "occupation", "income_band", "nationality", "kyc_status", "customer_status", "kyc_completeness_score", "onboarding_date"]
    tx = tx.merge(customers[[c for c in cust_cols if c in customers.columns]], on="customer_id", how="left", suffixes=("", "_customer"), validate="many_to_one")
    tx = tx.merge(devices, on="device_id", how="left", suffixes=("", "_device"), validate="many_to_one")
    tx = tx.merge(merchants, on="merchant_id", how="left", suffixes=("", "_merchant"), validate="many_to_one")

    opened = pd.to_datetime(tx.get("opened_date"), errors="coerce")
    onboarding = pd.to_datetime(tx.get("onboarding_date"), errors="coerce")
    first_seen = pd.to_datetime(tx.get("first_seen"), errors="coerce")
    merchant_onboarded = pd.to_datetime(tx.get("onboarded_date"), errors="coerce")
    tx["account_age_days"] = days_between(tx["_tx_time"], opened)
    tx["customer_tenure_days"] = days_between(tx["_tx_time"], onboarding)
    tx["customer_kyc_completeness_score"] = pd.to_numeric(tx.get("kyc_completeness_score"), errors="coerce")
    tx["device_age_days"] = days_between(tx["_tx_time"], first_seen)
    tx["merchant_age_days"] = days_between(tx["_tx_time"], merchant_onboarded)
    tx["merchant_outlet_count"] = pd.to_numeric(tx.get("outlet_count"), errors="coerce")
    tx["customer_record_available_at_tx"] = ((onboarding.notna()) & (onboarding <= tx["_tx_time"])).astype(float)
    tx["device_seen_before_tx"] = ((first_seen.notna()) & (first_seen <= tx["_tx_time"])).astype(float)
    tx["merchant_opened_before_tx"] = ((merchant_onboarded.notna()) & (merchant_onboarded <= tx["_tx_time"])).astype(float)

    tx = add_history_features(tx)
    # Map source columns to the exact model feature names.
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
    # Model expects string categories. Keep nulls for the pipeline imputer.
    for col in CATEGORICAL:
        tx[col] = tx[col].where(tx[col].notna(), np.nan)
    for col in NUMERIC:
        tx[col] = pd.to_numeric(tx[col], errors="coerce")
    if "scenario_label" not in tx.columns:
        raise ValueError("Kolom scenario_label tidak ditemukan pada transaksi.")
    tx["scenario_label"] = tx["scenario_label"].astype(str).str.upper().str.strip()
    return tx


def make_pipeline() -> Pipeline:
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=False))])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    print("Membaca dan membentuk fitur FCIP...")
    df = build_fcip_features()
    print(f"Total transaksi: {len(df):,}")
    print("Distribusi label sumber:")
    print(df["scenario_label"].value_counts(dropna=False).to_string())

    labelled = df[df["scenario_label"].isin(["NORMAL", "SUSPICIOUS"])].copy()
    labelled["target"] = (labelled["scenario_label"] == "SUSPICIOUS").astype(int)
    labelled = labelled.sort_values(["_tx_time", "transaction_id"], kind="mergesort").reset_index(drop=True)
    split = int(len(labelled) * 0.8)
    train, test = labelled.iloc[:split], labelled.iloc[split:]
    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise ValueError("Pembagian kronologis menghasilkan kelas yang tidak lengkap. Periksa distribusi label dan waktu transaksi.")

    X_train, y_train = train[FEATURES], train["target"]
    X_test, y_test = test[FEATURES], test["target"]
    model = make_pipeline()
    print(f"Melatih model pada {len(train):,} transaksi; pengujian pada {len(test):,} transaksi terbaru...")
    model.fit(X_train, y_train)
    prob_test = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    pred_test = (prob_test >= 0.5).astype(int)
    report = classification_report(y_test, pred_test, labels=[0, 1], target_names=["NORMAL", "SUSPICIOUS"], output_dict=True, zero_division=0)
    try:
        auc = float(roc_auc_score(y_test, prob_test))
        ap = float(average_precision_score(y_test, prob_test))
    except ValueError:
        auc, ap = None, None
    metrics = {
        "model_type": "RandomForestClassifier",
        "target_definition": {"0": "NORMAL", "1": "SUSPICIOUS", "excluded_from_training": "EDGE_CASE"},
        "split": "chronological 80% earliest train / 20% latest test",
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_period_start": str(test["_tx_time"].min()), "test_period_end": str(test["_tx_time"].max()),
        "threshold": 0.5, "precision_suspicious": float(precision_score(y_test, pred_test, zero_division=0)),
        "recall_suspicious": float(recall_score(y_test, pred_test, zero_division=0)),
        "f1_suspicious": float(f1_score(y_test, pred_test, zero_division=0)),
        "roc_auc": auc, "average_precision": ap,
        "confusion_matrix_labels_normal_suspicious": confusion_matrix(y_test, pred_test, labels=[0, 1]).tolist(),
        "classification_report": report,
        "warning": "Dataset FCIP ini sintetis. Metrik hanya berlaku pada pemisahan uji dataset ini, bukan bukti kinerja pada transaksi bank nyata. EDGE_CASE tidak digunakan dalam training/evaluasi biner.",
    }
    model_path = MODELS / "fcip_aml_random_forest_pipeline.joblib"
    joblib.dump(model, model_path)
    (MODELS / "fcip_model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nMETRIK TEST:")
    print(json.dumps({k: metrics[k] for k in ["train_rows", "test_rows", "precision_suspicious", "recall_suspicious", "f1_suspicious", "roc_auc", "average_precision", "confusion_matrix_labels_normal_suspicious"]}, indent=2))

    # Score all rows for the operational prototype; explicitly mark which rows are in held-out test period.
    print("\nMenghitung skor untuk seluruh transaksi (termasuk EDGE_CASE; labelnya tidak diubah)...")
    all_prob = model.predict_proba(df[FEATURES])[:, list(model.classes_).index(1)]
    scored = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype(str),
        "account_id": df["account_id"].astype(str),
        "merchant_id": df["merchant_id"].astype(str),
        "device_id": df["device_id"].astype("string"),
        "transaction_time": df["_tx_time"].astype(str),
        "amount_idr": pd.to_numeric(df["amount_idr"], errors="coerce"),
        "direction": df["direction"].astype(str),
        "transaction_type": df["transaction_type"].astype(str),
        "channel": df["channel"].astype(str),
        "source_label": df["scenario_label"],
        "synthetic_pattern": df["synthetic_pattern"].astype(str),
        "risk_score": all_prob,
        "risk_percent": np.round(all_prob * 100, 2),
        "prediction": np.where(all_prob >= 0.5, "SUSPICIOUS", "NORMAL"),
        "is_edge_case": df["scenario_label"].eq("EDGE_CASE"),
        "is_heldout_test_period": df["transaction_id"].isin(test["transaction_id"]),
    })
    scored_path = DATA / "fcip_scored_transactions.csv"
    scored.to_csv(scored_path, index=False)
    print(f"Model disimpan: {model_path}")
    print(f"Metrik disimpan: {MODELS / 'fcip_model_metrics.json'}")
    print(f"Skor transaksi disimpan: {scored_path}")
    print("CATATAN: skor untuk baris training adalah skor in-sample; gunakan metrik test terpisah untuk evaluasi.")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
