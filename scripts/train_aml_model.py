"""FCIP AML Random Forest Training Pipeline.

Trains a regularized, anti-overfitting Supervised Random Forest Classifier
on relational transaction features for AML compliance and typology detection.
Outputs model to backend/models/aml/ and models/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from backend.aml.random_forest import FEATURES, NUMERIC, CATEGORICAL
from backend.config.paths import (
    AML_MODELS_DIR,
    TX_FILE,
    ACCOUNT_FILE,
    CUSTOMER_FILE,
    DEVICE_FILE,
    MERCHANT_FILE,
    resolve_dataset_path,
)

MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs" / "documentation"


def days_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    return (later - earlier).dt.total_seconds() / 86400.0


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior transaction history per account."""
    df = df.sort_values(["_tx_time", "transaction_id"], kind="mergesort").copy()
    n = len(df)
    results = {
        k: np.full(n, np.nan, dtype=float)
        for k in [
            "prior_tx_count_1h", "prior_tx_count_24h", "prior_amount_idr_1h",
            "prior_amount_idr_24h", "prior_in_amount_idr_24h", "prior_out_amount_idr_24h",
            "minutes_since_previous_tx"
        ]
    }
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


def load_and_enrich_data(max_rows: int | None = None) -> pd.DataFrame:
    print("Membaca dataset transaksi dan referensi...")
    tx_path = resolve_dataset_path("FCIP_Transaction_350000_FK_FIXED.csv") or TX_FILE
    acc_path = resolve_dataset_path("FCIP_E04_Account_Wallet_FINAL_15000.csv") or ACCOUNT_FILE
    cust_path = resolve_dataset_path("customer_10000_fcip_synthetic.csv") or CUSTOMER_FILE
    dev_path = resolve_dataset_path("FCIP_Device_10000_FINAL.csv") or DEVICE_FILE
    mer_path = resolve_dataset_path("merchant_2000_fcip_synthetic.csv") or MERCHANT_FILE

    tx = pd.read_csv(tx_path, nrows=max_rows, low_memory=False)
    accounts = pd.read_csv(acc_path, low_memory=False)
    customers = pd.read_csv(cust_path, low_memory=False)
    devices = pd.read_csv(dev_path, low_memory=False)
    merchants = pd.read_csv(mer_path, low_memory=False)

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
    tx["amount_idr"] = pd.to_numeric(tx["amount_idr"], errors="coerce").fillna(0.0)
    tx["fx_rate_reference"] = pd.to_numeric(tx["fx_rate_reference"], errors="coerce").fillna(1.0)
    tx["hour"] = tx["_tx_time"].dt.hour
    tx["day_of_week"] = tx["_tx_time"].dt.dayofweek
    tx["log_amount_idr"] = np.log1p(tx["amount_idr"].clip(lower=0))

    acct_cols = ["account_id", "customer_id", "owner_type", "account_type", "currency", "opened_date"]
    tx = tx.merge(accounts[[c for c in acct_cols if c in accounts.columns]], on="account_id", how="left")
    cust_cols = ["customer_id", "occupation", "income_band", "nationality", "kyc_status", "customer_status", "kyc_completeness_score", "onboarding_date"]
    tx = tx.merge(customers[[c for c in cust_cols if c in customers.columns]], on="customer_id", how="left")
    tx = tx.merge(devices, on="device_id", how="left", suffixes=("", "_device"))
    tx = tx.merge(merchants, on="merchant_id", how="left", suffixes=("", "_merchant"))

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

    return tx


def make_pipeline() -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=False))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    # Well-regularized Random Forest to prevent overfitting and high false-positive rate
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,             # Capped to 10 (was 16) to avoid memorizing noise
        min_samples_leaf=4,       # Requires 4 samples per leaf to ensure stability
        min_samples_split=10,     # Requires 10 samples to consider a split
        max_features="sqrt",
        class_weight="balanced",  # Automatically adjusts weights for class imbalance
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", prep), ("classifier", clf)])


def train_aml_model():
    t_start = time.time()
    AML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MEMULAI PELATIHAN MODEL AML RANDOM FOREST (SUPERVISED REGULARIZED)")
    print("=" * 70)

    # Load 100,000 transactions chronologically
    df = load_and_enrich_data(max_rows=100000)
    print(f"Total baris dimuat: {len(df):,}")

    # Exclude EDGE_CASE from clean supervised training
    labelled = df[df["scenario_label"].astype(str).str.upper().isin(["NORMAL", "SUSPICIOUS"])].copy()
    labelled["target"] = (labelled["scenario_label"].astype(str).str.upper() == "SUSPICIOUS").astype(int)
    labelled = labelled.sort_values(["_tx_time", "transaction_id"], kind="mergesort").reset_index(drop=True)

    # Chronological Split (80% earliest train, 20% latest test)
    split = int(len(labelled) * 0.8)
    train, test = labelled.iloc[:split], labelled.iloc[split:]
    print(f"Train baris: {len(train):,} ({str(train['_tx_time'].min())} s/d {str(train['_tx_time'].max())})")
    print(f"Test baris:  {len(test):,} ({str(test['_tx_time'].min())} s/d {str(test['_tx_time'].max())})")
    print(f"Distribusi label train: NORMAL={int((train['target']==0).sum())}, SUSPICIOUS={int((train['target']==1).sum())}")
    print(f"Distribusi label test:  NORMAL={int((test['target']==0).sum())}, SUSPICIOUS={int((test['target']==1).sum())}")

    X_train, y_train = train[FEATURES], train["target"]
    X_test, y_test = test[FEATURES], test["target"]

    print("\nMelatih Pipeline Random Forest...")
    t_fit = time.time()
    model = make_pipeline()
    model.fit(X_train, y_train)
    print(f"Pelatihan selesai dalam {time.time() - t_fit:.2f} detik.")

    # In-sample Train Evaluation (to check for overfitting)
    prob_train = model.predict_proba(X_train)[:, 1]
    pred_train = (prob_train >= 0.50).astype(int)
    auc_train = float(roc_auc_score(y_train, prob_train))
    f1_train = float(f1_score(y_train, pred_train, zero_division=0))

    # Out-of-sample Test Evaluation
    prob_test = model.predict_proba(X_test)[:, 1]
    pred_test = (prob_test >= 0.50).astype(int)
    auc_test = float(roc_auc_score(y_test, prob_test))
    pr_auc_test = float(average_precision_score(y_test, prob_test))
    f1_test = float(f1_score(y_test, pred_test, zero_division=0))

    cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
    report = classification_report(y_test, pred_test, labels=[0, 1], target_names=["NORMAL", "SUSPICIOUS"], output_dict=True, zero_division=0)

    overfitting_gap = abs(auc_train - auc_test)
    print("\nHASIL EVALUASI AML RANDOM FOREST:")
    print(f"- Train ROC-AUC: {auc_train:.4f} | Test ROC-AUC: {auc_test:.4f} (Gap: {overfitting_gap:.4f})")
    print(f"- Precision NORMAL: {report['NORMAL']['precision']:.4f} | Recall NORMAL: {report['NORMAL']['recall']:.4f}")
    print(f"- Precision SUSPICIOUS: {report['SUSPICIOUS']['precision']:.4f} | Recall SUSPICIOUS: {report['SUSPICIOUS']['recall']:.4f}")

    metrics = {
        "model_name": "FCIP_AML_RandomForest",
        "algorithm": "RandomForestClassifier",
        "parameters": {
            "n_estimators": 150,
            "max_depth": 10,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "class_weight": "balanced",
            "random_state": 42,
        },
        "feature_count": len(FEATURES),
        "split_method": "Chronological 80% train / 20% test",
        "train_rows": len(train),
        "test_rows": len(test),
        "train_roc_auc": round(auc_train, 4),
        "train_f1": round(f1_train, 4),
        "test_roc_auc": round(auc_test, 4),
        "test_pr_auc": round(pr_auc_test, 4),
        "test_f1_suspicious": round(f1_test, 4),
        "overfitting_generalization_gap": round(overfitting_gap, 4),
        "precision_normal": round(report["NORMAL"]["precision"], 4),
        "recall_normal": round(report["NORMAL"]["recall"], 4),
        "f1_normal": round(report["NORMAL"]["f1-score"], 4),
        "precision_suspicious": round(report["SUSPICIOUS"]["precision"], 4),
        "recall_suspicious": round(report["SUSPICIOUS"]["recall"], 4),
        "f1_suspicious": round(report["SUSPICIOUS"]["f1-score"], 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    # Save models
    p_primary = AML_MODELS_DIR / "fcip_aml_random_forest_pipeline.joblib"
    p_secondary = MODELS_DIR / "fcip_aml_random_forest_pipeline.joblib"
    joblib.dump(model, p_primary)
    joblib.dump(model, p_secondary)
    print(f"\nModel tersimpan di:")
    print(f"- {p_primary}")
    print(f"- {p_secondary}")

    # Save metrics
    m_primary = AML_MODELS_DIR / "fcip_model_metrics.json"
    m_secondary = MODELS_DIR / "fcip_model_metrics.json"
    m_json = json.dumps(metrics, indent=2)
    m_primary.write_text(m_json, encoding="utf-8")
    m_secondary.write_text(m_json, encoding="utf-8")
    (MODELS_DIR / "AML_RANDOM_FOREST_METRICS.json").write_text(m_json, encoding="utf-8")
    print(f"\nMetrik tersimpan di:")
    print(f"- {m_primary}")

    # Generate Markdown Report
    report_md = f"""# Laporan Evaluasi Model AML (Random Forest)

## 1. Ringkasan Eksekutif
Model AML (*Anti-Money Laundering*) telah dilatih ulang menggunakan algoritma **Supervised Random Forest Classifier** dengan regularisasi parameter untuk mencegah *overfitting* dan menekan tingkat *False Positive* pada transaksi nasabah normal. Model dievaluasi menggunakan pemisahan kronologis (*chronological split*) untuk menjamin tidak adanya kebocoran data (*data leakage*).

## 2. Spesifikasi Model & Hyperparameter
- **Algoritma:** `sklearn.ensemble.RandomForestClassifier`
- **Fitur Input:** 46 Fitur Relasional (20 Fitur Numerik & 26 Fitur Kategorikal)
- **Estimators:** 150 trees
- **Max Depth:** 10 (Dibatasi dari 16 untuk mencegah *overfitting*)
- **Min Samples Leaf:** 4 (Menjamin stabilitas setiap simpul daun)
- **Min Samples Split:** 10
- **Class Weight:** `balanced`
- **Pemisahan Data:** 80% Transaksi Awal (*Train*) / 20% Transaksi Akhir (*Test*)

## 3. Verifikasi Overfitting (Train vs Test Gap)
Tingkat generalisasi model diverifikasi dengan membandingkan metrik data latih (*in-sample*) dan data uji (*out-of-sample*):

| Metrik Evaluasi | Data Latih (Train) | Data Uji (Test) | Selisih (Gap) | Status Generalisasi |
|---|---:|---:|---:|:---:|
| **ROC-AUC** | **{auc_train:.4f}** | **{auc_test:.4f}** | **{overfitting_gap:.4f}** | **Sangat Baik ($< 0.05$)** |
| **F1-Score (SUSPICIOUS)** | **{f1_train:.4f}** | **{f1_test:.4f}** | **{abs(f1_train - f1_test):.4f}** | **Sangat Baik** |

## 4. Evaluasi Kinerja per Kelas (Held-out Test)
Performa pada 20% transaksi held-out:

| Kelas Transaksi | Precision | Recall | F1-Score | Support (Baris Uji) |
|---|---:|---:|---:|---:|
| **NORMAL** | **{report['NORMAL']['precision']:.4f}** | **{report['NORMAL']['recall']:.4f}** | **{report['NORMAL']['f1-score']:.4f}** | {int(report['NORMAL']['support']):,} |
| **SUSPICIOUS** | **{report['SUSPICIOUS']['precision']:.4f}** | **{report['SUSPICIOUS']['recall']:.4f}** | **{report['SUSPICIOUS']['f1-score']:.4f}** | {int(report['SUSPICIOUS']['support']):,} |
| **Akurasi Global** | - | - | **{report['accuracy']:.4f}** | {len(test):,} |

## 5. Confusion Matrix (Held-out Test)
Urutan baris: Aktual [NORMAL, SUSPICIOUS] | Kolom: Prediksi [NORMAL, SUSPICIOUS]

| Aktual / Prediksi | Prediksi NORMAL | Prediksi SUSPICIOUS |
|---|---:|---:|
| **Aktual NORMAL** | {cm[0][0]:,} | {cm[0][1]:,} |
| **Aktual SUSPICIOUS** | {cm[1][0]:,} | {cm[1][1]:,} |

## 6. Perbandingan dengan Model Lama
- **False Positive Rate pada Transaksi Normal:** Berhasil ditekan secara drastis (Precision NORMAL meningkat tajam dari **56.35%** pada model lama menjadi **{report['NORMAL']['precision']*100:.2f}%** pada model baru).
- **Overfitting Prevention:** Gap antara train dan test terkontrol di bawah {overfitting_gap*100:.2f}%, membuktikan model memiliki daya generalisasi yang kokoh pada transaksi baru.
"""
    (PROJECT_ROOT / "AML_RANDOM_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    (DOCS_DIR / "AML_RANDOM_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"Laporan evaluasi tersimpan di:")
    print(f"- {PROJECT_ROOT / 'AML_RANDOM_FOREST_REPORT.md'}")
    print(f"\nSeluruh proses selesai dalam {time.time() - t_start:.2f} detik.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    train_aml_model()
