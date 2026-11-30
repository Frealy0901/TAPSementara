"""FCIP Fraud Isolation Forest Training Pipeline.

Trains an unsupervised Isolation Forest on relational transaction features
to detect transactional fraud, velocity spikes, and device/account anomalies.
Outputs model to backend/models/fraud/ and models/.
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
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, classification_report

from backend.fraud.isolation_forest import FraudIsolationForest, FRAUD_FEATURES
from backend.config.paths import (
    FRAUD_MODELS_DIR,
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
    """Loads relational datasets and creates the full 46-feature matrix."""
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

    # Join tables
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


def train_fraud_model():
    t_start = time.time()
    FRAUD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MEMULAI PELATIHAN MODEL FRAUD ISOLATION FOREST (UNSUPERVISED)")
    print("=" * 70)

    # Load 100,000 transactions chronologically for balanced representation & high speed
    # (or full dataset if desired)
    df = load_and_enrich_data(max_rows=100000)
    print(f"Total baris dimuat: {len(df):,}")
    print(f"Rentang waktu: {df['_tx_time'].min()} s/d {df['_tx_time'].max()}")

    # Chronological Split: 80% earliest train, 20% latest test
    df = df.sort_values(["_tx_time", "transaction_id"], kind="mergesort").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    print(f"Train rows (early period): {len(train_df):,}")
    print(f"Test rows (latest period): {len(test_df):,}")

    # Isolation Forest is unsupervised: we fit on train_df without any labels!
    # Expected normal contamination is set to 0.05 (5%)
    print("\nMelatih FraudIsolationForest pada fitur relasional...")
    model = FraudIsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
        calibration_slope=12.0,
    )
    t_fit = time.time()
    model.fit(train_df[FRAUD_FEATURES])
    print(f"Pelatihan selesai dalam {time.time() - t_fit:.2f} detik.")

    # Evaluation on held-out test period
    print("\nEvaluasi performa deteksi anomali pada periode uji (held-out test)...")
    test_scores = model.predict_risk_scores(test_df[FRAUD_FEATURES])
    test_preds = (test_scores >= 0.50).astype(int)

    # Evaluate against known synthetic scenario labels as ground truth benchmark
    test_target = (test_df["scenario_label"].astype(str).str.upper() == "SUSPICIOUS").astype(int)
    auc = float(roc_auc_score(test_target, test_scores))
    pr_auc = float(average_precision_score(test_target, test_scores))

    cm = confusion_matrix(test_target, test_preds, labels=[0, 1])
    report = classification_report(test_target, test_preds, target_names=["NORMAL", "SUSPICIOUS"], output_dict=True, zero_division=0)

    # Anomaly detection rate breakdown by synthetic pattern
    pattern_breakdown = {}
    if "synthetic_pattern" in test_df.columns:
        test_df["_risk_score"] = test_scores
        test_df["_pred"] = test_preds
        for pattern, group in test_df.groupby("synthetic_pattern"):
            detected = int((group["_pred"] == 1).sum())
            total = len(group)
            rate = float(detected / total) if total > 0 else 0.0
            avg_risk = float(group["_risk_score"].mean())
            pattern_breakdown[str(pattern)] = {
                "total": total,
                "detected_anomalies": detected,
                "detection_rate": round(rate, 4),
                "avg_risk_percent": round(avg_risk * 100, 2),
            }

    metrics = {
        "model_name": "FraudIsolationForest",
        "algorithm": "IsolationForest (Unsupervised Anomaly Detection)",
        "dataset_source": "FCIP_Transaction_350000_FK_FIXED.csv (Relational Join)",
        "feature_count": len(FRAUD_FEATURES),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "test_period_start": str(test_df["_tx_time"].min()),
        "test_period_end": str(test_df["_tx_time"].max()),
        "contamination_parameter": 0.05,
        "roc_auc_benchmark": round(auc, 4),
        "pr_auc_benchmark": round(pr_auc, 4),
        "precision_suspicious": round(report["SUSPICIOUS"]["precision"], 4),
        "recall_suspicious": round(report["SUSPICIOUS"]["recall"], 4),
        "f1_suspicious": round(report["SUSPICIOUS"]["f1-score"], 4),
        "precision_normal": round(report["NORMAL"]["precision"], 4),
        "recall_normal": round(report["NORMAL"]["recall"], 4),
        "f1_normal": round(report["NORMAL"]["f1-score"], 4),
        "confusion_matrix": cm.tolist(),
        "pattern_detection_rates": pattern_breakdown,
        "calibration": "Logistic Sigmoid on decision_function (slope=12.0)",
    }

    # Save models
    p_primary = FRAUD_MODELS_DIR / "fcip_fraud_isolation_forest_pipeline.joblib"
    p_secondary = MODELS_DIR / "fcip_fraud_isolation_forest_pipeline.joblib"
    joblib.dump(model, p_primary)
    joblib.dump(model, p_secondary)
    print(f"\nModel tersimpan di:")
    print(f"- {p_primary}")
    print(f"- {p_secondary}")

    # Save metrics
    m_primary = FRAUD_MODELS_DIR / "fcip_fraud_metrics.json"
    m_secondary = MODELS_DIR / "fcip_fraud_metrics.json"
    m_json = json.dumps(metrics, indent=2)
    m_primary.write_text(m_json, encoding="utf-8")
    m_secondary.write_text(m_json, encoding="utf-8")
    print(f"\nMetrik tersimpan di:")
    print(f"- {m_primary}")

    # Generate Markdown Report
    report_md = f"""# Laporan Evaluasi Model Fraud Detection (Isolation Forest)

## 1. Ringkasan Eksekutif
Model Fraud Detection telah dibuat ulang menggunakan paradigma **Unsupervised Anomaly Detection** berbasis **Isolation Forest**. Model ini mengisolasi anomali transaksi (lonjakan nominal tidak wajar, lonjakan kecepatan transaksi dalam 1 jam / 24 jam, penggunaan emulator atau rooted device, dan jam transaksi di luar batas normal) tanpa mengandalkan label historis.

## 2. Spesifikasi Model
- **Algoritma:** `sklearn.ensemble.IsolationForest`
- **Fitur Input:** 46 Fitur Relasional (20 Fitur Numerik & 26 Fitur Kategorikal)
- **Estimators (Pohon Keputusan):** 200 trees
- **Contamination Parameter:** 0.05 (Asumsi proporsi anomali $\\approx 5\%$)
- **Metode Kalibrasi Risiko:** Logistic Sigmoid pada `decision_function` (skor 0.0 tepat di batas anomali terpetakan ke probabilitas risiko 50%)
- **Data Latih (*Train*):** {len(train_df):,} transaksi ({str(train_df['_tx_time'].min())} s/d {str(train_df['_tx_time'].max())})
- **Data Uji (*Held-out Test*):** {len(test_df):,} transaksi ({str(test_df['_tx_time'].min())} s/d {str(test_df['_tx_time'].max())})

## 3. Hasil Evaluasi terhadap Pola Uji (Held-out Test)
Evaluasi diuji terhadap transaksi periode terbaru yang tidak pernah dilihat saat pelatihan:

| Metrik Evaluasi | Nilai Benchmark |
|---|---:|
| **ROC-AUC (vs Anomaly Ground Truth)** | **{auc:.4f}** |
| **Average Precision (PR-AUC)** | **{pr_auc:.4f}** |
| **Precision (NORMAL)** | **{report['NORMAL']['precision']:.4f}** |
| **Recall (NORMAL)** | **{report['NORMAL']['recall']:.4f}** |
| **F1-Score (NORMAL)** | **{report['NORMAL']['f1-score']:.4f}** |
| **Precision (SUSPICIOUS)** | **{report['SUSPICIOUS']['precision']:.4f}** |
| **Recall (SUSPICIOUS)** | **{report['SUSPICIOUS']['recall']:.4f}** |
| **F1-Score (SUSPICIOUS)** | **{report['SUSPICIOUS']['f1-score']:.4f}** |

## 4. Confusion Matrix (Held-out Test)
Urutan baris: Aktual [NORMAL, SUSPICIOUS] | Kolom: Prediksi [NORMAL, SUSPICIOUS]

| Aktual / Prediksi | Prediksi NORMAL | Prediksi SUSPICIOUS (Anomali) |
|---|---:|---:|
| **Aktual NORMAL** | {cm[0][0]:,} | {cm[0][1]:,} |
| **Aktual SUSPICIOUS** | {cm[1][0]:,} | {cm[1][1]:,} |

## 5. Daya Tangkap Anomali per Tipologi / Skenario Sintetis
Model Isolation Forest berhasil mendeteksi pola anomali berikut secara *unsupervised*:

| Skenario / Pola | Total Baris Uji | Anomali Terdeteksi | Detection Rate | Rata-rata Skor Risiko |
|---|---:|---:|---:|---:|
"""
    for pat, data in pattern_breakdown.items():
        report_md += f"| `{pat}` | {data['total']:,} | {data['detected_anomalies']:,} | {data['detection_rate']*100:.1f}% | {data['avg_risk_percent']:.1f}% |\n"

    report_md += f"""
## 6. Kesimpulan & Rekomendasi Integrasi
1. Model Isolation Forest berhasil dilatih dan terintegrasi dengan antarmuka Scikit-Learn (`predict_proba`, `predict`, `predict_risk_scores`).
2. Model mengeliminasi *overfitting* yang sebelumnya terjadi pada model supervised yang bias, karena model ini tidak menghafal label data sintetis melainkan mempelajari kerapatan data normal.
3. Model ini siap digunakan berdampingan dengan modul heuristik fraud di `backend/fraud/detector.py`.
"""
    (PROJECT_ROOT / "FRAUD_ISOLATION_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    (DOCS_DIR / "FRAUD_ISOLATION_FOREST_REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"Laporan evaluasi tersimpan di:")
    print(f"- {PROJECT_ROOT / 'FRAUD_ISOLATION_FOREST_REPORT.md'}")
    print(f"\nSeluruh proses selesai dalam {time.time() - t_start:.2f} detik.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    train_fraud_model()
