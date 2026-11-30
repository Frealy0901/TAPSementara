"""Dataset Management and Staging Upload Routes.

Handles dataset listing, upload of transaction batches, validation,
scoring and integration into the alerts stream, as well as test dummy generation.
"""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import re
import uuid
from flask import Blueprint, jsonify, request
import pandas as pd

from backend.config.paths import STAGING_DIR
from backend.services.auth_service import get_current_user
from backend.services.dataset_service import (
    ALLOWED_LABELS,
    MAX_UPLOAD_BYTES,
    generate_dummy_batch,
    process_staged_dataset,
    read_registry,
    score_and_integrate_dataset,
    update_dataset_registry,
    write_registry,
)

dataset_bp = Blueprint("dataset_bp", __name__)


@dataset_bp.get("/api/datasets")
def list_datasets():
    """Lists staged uploads in the registry."""
    return jsonify({"ok": True, "datasets": read_registry()})


@dataset_bp.get("/api/datasets/recent")
def recent_datasets():
    """Returns recent fraud and AML datasets for UI selector widgets."""
    reg = read_registry()
    fraud_datasets = []
    aml_datasets = []
    all_datasets = []

    for r in reg:
        d_id = str(r.get("dataset_id") or r.get("upload_id") or "")
        name = str(r.get("dataset_name") or r.get("filename") or d_id)
        d_type = (r.get("dataset_type") or r.get("type") or "AML").upper()
        if "FRAUD" in name.upper() or "FRAUD" in str(r.get("category", "")).upper():
            d_type = "FRAUD"

        status = r.get("processing_status") or "COMPLETED"
        if status in ("PROCESSED", "SUCCESS"):
            status = "COMPLETED"

        item = {
            "upload_id": d_id,
            "dataset_name": name,
            "dataset_type": d_type,
            "total_rows": int(r.get("rows") or r.get("total_rows") or 0),
            "upload_date": str(r.get("uploaded_at") or r.get("created_at") or "")[:19].replace("T", " "),
            "processing_status": status,
            "selectable": True,
            "is_latest": False,
            "is_new": False,
        }
        all_datasets.append(item)
        if d_type == "FRAUD":
            fraud_datasets.append(item)
        else:
            aml_datasets.append(item)

    if fraud_datasets:
        fraud_datasets[0]["is_latest"] = True
    if aml_datasets:
        aml_datasets[0]["is_latest"] = True

    return jsonify({
        "ok": True,
        "fraud_datasets": fraud_datasets,
        "aml_datasets": aml_datasets,
        "datasets": all_datasets,
        "default_fraud_upload_id": fraud_datasets[0]["upload_id"] if fraud_datasets else None,
        "default_aml_upload_id": aml_datasets[0]["upload_id"] if aml_datasets else None,
    })


@dataset_bp.post("/api/datasets/process")
def process_dataset_endpoint():
    """Triggers backend processor for a staged dataset."""
    payload = request.get_json(silent=True) or {}
    dataset_id = str(payload.get("dataset_id", "")).strip()
    if not dataset_id:
        return jsonify({"ok": False, "error": "dataset_id wajib diisi."}), 400

    entry = next((x for x in read_registry() if x.get("dataset_id") == dataset_id), None)
    if not entry:
        return jsonify({"ok": False, "error": "Dataset tidak ditemukan."}), 404
    if entry.get("processing_status") == "PROCESSED":
        return jsonify({"ok": False, "error": "Dataset ini sudah diproses. Tidak dijalankan ulang untuk mencegah duplikasi."}), 409

    update_dataset_registry(dataset_id, processing_status="PROCESSING")
    result = process_staged_dataset(dataset_id)
    update_dataset_registry(
        dataset_id,
        processing_status="PROCESSED" if result.get("ok") else "FAILED",
        processing_result=result,
        processed_at=datetime.now(timezone.utc).isoformat() if result.get("ok") else None,
    )
    return jsonify({"ok": result.get("ok", False), "dataset_id": dataset_id, "processing": result}), (200 if result.get("ok") else 422)


@dataset_bp.post("/api/datasets/upload")
def upload_dataset():
    """Uploads CSV or Excel transaction files, validates them, and scores with ML."""
    current_usr = get_current_user()
    if current_usr:
        r = str(current_usr.get("role", "")).lower()
        if r not in ["admin", "analyst", "data_engineer"]:
            return jsonify({"ok": False, "error": f"Akses ditolak: role '{r}' tidak diizinkan mengunggah dataset."}), 403
        if r == "investigator":
            return jsonify({"ok": False, "error": "Peran Investigator dilarang mengunggah dataset."}), 403

    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return jsonify({"ok": False, "error": "Pilih file CSV atau Excel (.xlsx) terlebih dahulu."}), 400

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls"}:
        return jsonify({"ok": False, "error": "Format file harus CSV (.csv) atau Excel (.xlsx, .xls)."}), 400

    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        return jsonify({"ok": False, "error": "File kosong."}), 400
    if len(raw) > MAX_UPLOAD_BYTES:
        return jsonify({"ok": False, "error": "Ukuran file melebihi batas 50 MB."}), 413

    try:
        if suffix == ".csv":
            frame = pd.read_csv(BytesIO(raw), low_memory=False)
        else:
            frame = pd.read_excel(BytesIO(raw), engine="openpyxl")
    except Exception as exc:
        return jsonify({"ok": False, "error": f"File tidak dapat dibaca: {exc}"}), 400

    if frame.empty:
        return jsonify({"ok": False, "error": "Dataset tidak memiliki baris data."}), 400

    frame.columns = [str(c).strip() for c in frame.columns]

    has_amount = any(c in frame.columns for c in ["amount_idr", "amount", "amount_original"])
    has_time = any(c in frame.columns for c in ["value_datetime_utc", "transaction_time", "transaction_timestamp", "created_at"])
    if not has_amount or not has_time:
        return jsonify({
            "ok": False,
            "error": "Dataset harus memiliki kolom tanggal transaksi (value_datetime_utc / transaction_time) dan nominal (amount_idr / amount)."
        }), 400

    label_col = "scenario_label" if "scenario_label" in frame.columns else "source_label" if "source_label" in frame.columns else None
    if label_col:
        labels = frame[label_col].astype(str).str.strip().str.upper()
        label_counts = labels.value_counts(dropna=False).to_dict()
        unknown = sorted(set(labels.unique()) - ALLOWED_LABELS - {"NAN", "NONE", ""})
        label_summary = ", ".join(f"{k}: {int(v)}" for k, v in label_counts.items())
        label_warning = f"Label tidak dikenal: {', '.join(unknown)}" if unknown else None
    else:
        label_summary = "Tidak ada kolom label"
        label_warning = None

    time_col = "value_datetime_utc" if "value_datetime_utc" in frame.columns else "transaction_time" if "transaction_time" in frame.columns else None
    dt = pd.to_datetime(frame[time_col], errors="coerce", utc=True) if time_col else pd.Series([pd.Timestamp.now()] * len(frame))
    amount_col = "amount_idr" if "amount_idr" in frame.columns else "amount" if "amount" in frame.columns else "amount_original"
    amount = pd.to_numeric(frame[amount_col], errors="coerce")
    invalid_dt = int(dt.isna().sum())
    invalid_amount = int(amount.isna().sum())

    dataset_name = (request.form.get("dataset_name") or Path(upload.filename).stem).strip()[:80]
    source = (request.form.get("source") or "Upload User").strip()[:120]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(upload.filename).name)[:100] or f"dataset{suffix}"
    dataset_id = uuid.uuid4().hex[:12]
    stored_name = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{dataset_id}_{safe_name}"
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    target = STAGING_DIR / stored_name
    target.write_bytes(raw)

    scoring_error = None
    scoring_stats = {}
    try:
        new_scored, scoring_stats = score_and_integrate_dataset(frame, dataset_id=dataset_id, dataset_name=dataset_name)
    except Exception as exc:
        scoring_error = str(exc)
        print(f"Error scoring upload: {exc}")

    entry = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "source": source,
        "filename": stored_name,
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": list(frame.columns),
        "label_summary": label_summary,
        "invalid_datetime_rows": invalid_dt,
        "invalid_amount_rows": invalid_amount,
        "label_warning": label_warning,
        "status": "VALIDATED" if invalid_dt == 0 and invalid_amount == 0 else "NEEDS_REVIEW",
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "note": "Scored with ML Random Forest and integrated into dashboard.",
        "processing_status": "PROCESSED" if not scoring_error else "FAILED",
        "scoring_stats": scoring_stats,
    }

    registry = read_registry()
    registry.insert(0, entry)
    write_registry(registry)

    susp_count = scoring_stats.get("predicted_suspicious", 0)
    high_count = scoring_stats.get("high_risk", 0)
    msg = (f"Berhasil mengimpor {len(frame):,} transaksi dari {upload.filename}. "
           f"Model ML mendeteksi {susp_count:,} transaksi mencurigakan ({high_count:,} risiko tinggi). "
           f"Dashboard dan Alert Queue langsung diperbarui!")

    return jsonify({
        "ok": True,
        "message": msg,
        "dataset": entry,
        "scoring_stats": scoring_stats,
    }), 201


@dataset_bp.route("/api/dummy/generate", methods=["GET", "POST"])
def api_generate_dummy():
    """Generates synthetic test transactions."""
    try:
        records = generate_dummy_batch()
        return jsonify({"ok": True, "count": len(records), "transactions": records})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@dataset_bp.post("/api/fraud/upload")
def upload_fraud():
    """Processes relational Fraud multi-dataset uploads with Fraud Isolation Forest pipeline."""
    try:
        from backend.fraud.processor import execute_fraud_pipeline, identify_dataset_type
        from backend.utils.db import get_db_cursor
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Modul Fraud processor tidak tersedia: {exc}"}), 500

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        single_f = request.files.get("file")
        if single_f:
            uploaded_files = [single_f]

    if not uploaded_files:
        return jsonify({"ok": False, "error": "Pilih minimal satu file dataset Fraud."}), 400

    batch_name = (request.form.get("dataset_name") or "Fraud Dataset Batch").strip()[:80]
    try:
        threshold = float(request.form.get("threshold", 0.5))
    except (ValueError, TypeError):
        threshold = 0.5

    batch_id = f"FRD-BATCH-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    frames = {}

    for f in uploaded_files:
        if not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in [".csv", ".xlsx", ".xls"]:
            continue
        try:
            if ext == ".csv":
                df = pd.read_csv(f.stream, low_memory=False)
            else:
                df = pd.read_excel(f.stream, engine="openpyxl")
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Gagal membaca file '{f.filename}': {exc}"}), 400

        df.columns = [str(c).strip() for c in df.columns]
        assigned_type = request.form.get(f"type_{f.filename}") or request.form.get("dataset_type")
        if not assigned_type:
            assigned_type = identify_dataset_type(list(df.columns))
        frames[assigned_type.lower()] = df

    if "transaction" not in frames:
        return jsonify({"ok": False, "error": "Dataset transaksi ('transaction') wajib disertakan dalam upload Fraud."}), 400

    current_user = get_current_user()
    user_id = current_user.get("user_id") if current_user else "usr_admin"

    try:
        pipeline_res = execute_fraud_pipeline(
            frames=frames,
            user_id=user_id,
            batch_id=batch_id,
            dataset_name=batch_name,
            threshold=threshold
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Eksekusi pipeline Fraud Isolation Forest gagal: {exc}"}), 500

    if not pipeline_res.get("ok"):
        return jsonify(pipeline_res), 422

    # Map pipeline result for frontend
    total_tx = pipeline_res.get("total_transactions", 0)
    susp_cnt = pipeline_res.get("predicted_suspicious", 0)
    risk_breakdown = pipeline_res.get("risk_breakdown", {})
    high_cnt = risk_breakdown.get("high", 0) + risk_breakdown.get("critical", 0)
    alerts_created = pipeline_res.get("fraud_alerts_created", 0)

    # Format sample transactions for preview table
    sample_txs = []
    if "sample_alerts" in pipeline_res:
        for sa in pipeline_res["sample_alerts"]:
            score_float = float(sa.get("risk_score", 0)) / 100.0 if float(sa.get("risk_score", 0)) > 1.0 else float(sa.get("risk_score", 0))
            sample_txs.append({
                "transaction_id": sa.get("transaction_id"),
                "account_id": sa.get("account_id"),
                "amount_idr": sa.get("amount_idr"),
                "channel": "MOBILE_APP",
                "fraud_score": score_float,
                "risk_level": sa.get("risk_level", "HIGH"),
                "rules_triggered": sa.get("reason", "Fraud Isolation Forest")
            })

    frontend_pipeline_result = {
        "total_transactions": total_tx,
        "fraud_detected": susp_cnt,
        "high_risk": high_cnt,
        "alerts_created": alerts_created,
        "sample_transactions": sample_txs
    }

    # Register in dataset_registry so global selectors see it
    registry_entry = {
        "dataset_id": batch_id,
        "upload_id": batch_id,
        "dataset_name": batch_name,
        "dataset_type": "FRAUD",
        "category": "FRAUD",
        "filename": f"{batch_id}.csv",
        "rows": total_tx,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "processing_status": "COMPLETED",
        "note": "Scored with Fraud Isolation Forest pipeline and integrated into alerts."
    }
    registry = read_registry()
    registry.insert(0, registry_entry)
    write_registry(registry)

    return jsonify({
        "ok": True,
        "message": f"Dataset Fraud '{batch_name}' berhasil diproses oleh Fraud Isolation Forest! {susp_cnt} anomali terdeteksi.",
        "batch_id": batch_id,
        "pipeline_result": frontend_pipeline_result
    }), 201


@dataset_bp.get("/api/fraud/batches")
def get_fraud_batches():
    """Returns list of processed fraud dataset batches from upload_batches table."""
    try:
        from backend.utils.db import get_db_cursor
        with get_db_cursor(commit=False) as cur:
            cur.execute("""
                SELECT 
                    batch_id, dataset_name, filename, total_rows, predicted_suspicious,
                    high_risk, medium_risk, low_risk, status AS processing_status,
                    user_id, created_at, files_summary
                FROM upload_batches
                WHERE upload_type = 'FRAUD' OR dataset_name LIKE '%Fraud%'
                ORDER BY created_at DESC
                LIMIT 50
            """)
            batches = cur.fetchall() or []
            for b in batches:
                if b.get("created_at") and hasattr(b["created_at"], "strftime"):
                    b["created_at"] = b["created_at"].strftime("%Y-%m-%d %H:%M:%S")
            return jsonify({"ok": True, "batches": batches})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memuat fraud batches: {exc}"}), 500

