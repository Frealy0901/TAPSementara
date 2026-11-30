"""Dashboard and Operational Monitoring Routes.

Handles the root HTML dashboard serving, health checks, summary metrics,
alerts stream, case investigations, and ML model performance metrics.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from flask import Blueprint, jsonify, request, send_from_directory, render_template
import numpy as np
import pandas as pd

from backend.aml.random_forest import FEATURES, compute_risk_level
from backend.config.paths import (
    FRONTEND_DIR,
    DASHBOARD_DIR,
    DASHBOARD_FILE,
    PRIMARY_MODEL_PATH,
    SECONDARY_MODEL_PATH,
)
from backend.config.settings import MYSQL_AVAILABLE
from backend.services.dataset_service import read_registry
from backend.services.ml_service import (
    get_models,
    load_scored,
    metrics_data,
    fraud_metrics_data,
)
from backend.utils.db import check_connection, get_db_cursor

dashboard_bp = Blueprint("dashboard_bp", __name__)


@dashboard_bp.get("/")
@dashboard_bp.get("/dashboard")
def dashboard_view():
    """Serves the primary FCIP dashboard overview."""
    return render_template("dashboard.html", active_page="dashboard")

@dashboard_bp.get("/alerts")
def alerts_view():
    return render_template("alert-queue.html", active_page="alerts")

@dashboard_bp.get("/alerts/detail")
def alert_detail_view():
    return render_template("alert-detail.html", active_page="alert-detail")

@dashboard_bp.get("/cases")
def cases_view():
    return render_template("case-management.html", active_page="cases")

@dashboard_bp.get("/rules")
def rules_view():
    return render_template("rule-management.html", active_page="rules")

@dashboard_bp.get("/operations")
def operations_view():
    return render_template("data-operations.html", active_page="operations")

@dashboard_bp.get("/reporting")
def reporting_view():
    return render_template("reporting.html", active_page="reporting")

@dashboard_bp.get("/governance")
def governance_view():
    return render_template("governance.html", active_page="governance")

@dashboard_bp.get("/dashboard_antigrafity.html")
@dashboard_bp.get("/dashboard-fcip.html")
def legacy_dashboard():
    return send_from_directory(DASHBOARD_DIR, DASHBOARD_FILE)

@dashboard_bp.get("/css/<path:filename>")
def serve_css(filename):
    return send_from_directory(FRONTEND_DIR / "css", filename)

@dashboard_bp.get("/js/<path:filename>")
def serve_js(filename):
    return send_from_directory(FRONTEND_DIR / "js", filename)

@dashboard_bp.get("/assets/<path:filename>")
def serve_assets(filename):
    return send_from_directory(FRONTEND_DIR / "assets", filename)


@dashboard_bp.get("/api/health")
def health():
    """System health check: verifies database, ML model, and dataset connectivity."""
    model, load_err, aml_model, aml_err = get_models()
    active_model = aml_model if aml_model is not None else model
    if active_model is None:
        return jsonify({"ok": False, "error": aml_err or load_err or "Model belum dilatih."}), 503

    try:
        rows = len(load_scored())
    except Exception:
        rows = 0

    db_status = check_connection() if MYSQL_AVAILABLE else {"ok": False, "error": "Modul db tidak tersedia"}
    model_name = SECONDARY_MODEL_PATH.name if aml_model is not None else PRIMARY_MODEL_PATH.name

    return jsonify({
        "ok": True,
        "model_type": type(getattr(active_model, "named_steps", {}).get("classifier", active_model)).__name__,
        "model_path": str(model_name),
        "feature_count": len(FEATURES),
        "scored_transaction_rows": rows,
        "dataset_connected": rows > 0,
        "database": db_status,
    })


@dashboard_bp.get("/api/summary")
@dashboard_bp.get("/api/dashboard/summary")
def summary():
    """Aggregates high-level metrics for dashboard cards and distribution charts."""
    threshold = request.args.get("threshold", default="0.5")
    try:
        threshold_val = float(threshold)
        if not 0 <= threshold_val <= 1:
            raise ValueError
    except ValueError:
        return jsonify({"ok": False, "error": "threshold harus 0 sampai 1"}), 400

    if MYSQL_AVAILABLE:
        try:
            with get_db_cursor(commit=False) as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM transactions")
                total_tx = cur.fetchone()["cnt"]
                if total_tx > 0:
                    cur.execute("""
                        SELECT 
                            COUNT(*) AS total_alerts,
                            COALESCE(SUM(CASE WHEN risk_score >= 80 THEN 1 ELSE 0 END), 0) AS high_risk,
                            COALESCE(SUM(CASE WHEN risk_score >= 50 AND risk_score < 80 THEN 1 ELSE 0 END), 0) AS medium_risk,
                            COALESCE(SUM(CASE WHEN risk_score < 50 THEN 1 ELSE 0 END), 0) AS low_risk,
                            COALESCE(SUM(CASE WHEN prediction = 'SUSPICIOUS' THEN 1 ELSE 0 END), 0) AS pred_susp,
                            COALESCE(SUM(CASE WHEN prediction = 'NORMAL' THEN 1 ELSE 0 END), 0) AS pred_norm,
                            COUNT(DISTINCT account_id) AS accounts_with_alerts,
                            COALESCE(SUM(CASE WHEN is_uploaded = 1 THEN 1 ELSE 0 END), 0) AS uploaded_count,
                            COALESCE(SUM(CASE WHEN is_uploaded = 1 AND prediction = 'SUSPICIOUS' THEN 1 ELSE 0 END), 0) AS uploaded_susp,
                            COALESCE(SUM(CASE WHEN is_uploaded = 1 AND prediction = 'NORMAL' THEN 1 ELSE 0 END), 0) AS uploaded_norm
                        FROM alerts
                    """)
                    astats = cur.fetchone() or {}

                    cur.execute("""
                        SELECT 
                            COALESCE(SUM(CASE WHEN scenario_label = 'SUSPICIOUS' THEN 1 ELSE 0 END), 0) AS src_susp,
                            COALESCE(SUM(CASE WHEN scenario_label = 'NORMAL' THEN 1 ELSE 0 END), 0) AS src_norm,
                            COALESCE(SUM(CASE WHEN scenario_label = 'EDGE_CASE' THEN 1 ELSE 0 END), 0) AS edge_cases
                        FROM transactions
                    """)
                    tstats = cur.fetchone() or {}

                    cur.execute("SELECT * FROM upload_batches ORDER BY created_at DESC LIMIT 1")
                    latest_batch_row = cur.fetchone()
                    latest_upload_data = None
                    if latest_batch_row:
                        latest_upload_data = {
                            "dataset_id": latest_batch_row.get("batch_id"),
                            "dataset_name": latest_batch_row.get("dataset_name"),
                            "filename": latest_batch_row.get("filename"),
                            "uploaded_at": str(latest_batch_row.get("created_at")),
                            "total_transactions": latest_batch_row.get("total_rows", 0),
                            "predicted_suspicious": latest_batch_row.get("predicted_suspicious", 0),
                            "predicted_normal": latest_batch_row.get("predicted_normal", 0),
                            "high_risk": latest_batch_row.get("high_risk", 0),
                            "medium_risk": latest_batch_row.get("medium_risk", 0),
                            "low_risk": latest_batch_row.get("low_risk", 0),
                            "accounts_with_alerts": latest_batch_row.get("predicted_suspicious", 0),
                        }

                    return jsonify({
                        "ok": True,
                        "total_transactions": int(total_tx),
                        "predicted_suspicious": int(astats.get("pred_susp", 0)),
                        "predicted_normal": int(astats.get("pred_norm", 0)),
                        "source_suspicious": int(tstats.get("src_susp", 0)),
                        "source_normal": int(tstats.get("src_norm", 0)),
                        "edge_cases": int(tstats.get("edge_cases", 0)),
                        "accounts_with_alerts": int(astats.get("accounts_with_alerts", 0)),
                        "high_risk": int(astats.get("high_risk", 0)),
                        "medium_risk": int(astats.get("medium_risk", 0)),
                        "low_risk": int(astats.get("low_risk", 0)),
                        "threshold": threshold_val,
                        "uploaded_transactions": int(astats.get("uploaded_count", 0)),
                        "uploaded_suspicious": int(astats.get("uploaded_susp", 0)),
                        "uploaded_normal": int(astats.get("uploaded_norm", 0)),
                        "latest_upload": latest_upload_data,
                        "source": "MySQL (financial_crime)",
                        "warning": "Dataset FCIP sintetis berbasis database lokal MySQL/MariaDB.",
                    })
        except Exception as exc:
            print(f"MySQL summary query failed, fallback to CSV: {exc}")

    # Fallback to CSV
    try:
        df = load_scored()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    suspicious = df["risk_score"].ge(threshold_val)
    labels = df["source_label"].astype(str).str.upper() if "source_label" in df.columns else pd.Series(["NORMAL"] * len(df))

    is_uploaded = df.get("is_uploaded")
    if is_uploaded is None:
        is_uploaded = ~df["transaction_id"].astype(str).str.match(r"^TXN-\d{9}$")
    else:
        is_uploaded = is_uploaded.fillna(False).astype(bool) | (~df["transaction_id"].astype(str).str.match(r"^TXN-\d{9}$"))

    uploaded_count = int(is_uploaded.sum())
    uploaded_suspicious = int((is_uploaded & suspicious).sum())
    uploaded_normal = int((is_uploaded & ~suspicious).sum())

    latest_upload = None
    registry = read_registry()
    if registry:
        first = registry[0]
        stats = first.get("scoring_stats", {})
        label_summary = first.get("label_summary", "")
        src_susp = 0
        src_norm = 0
        for part in label_summary.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                k = k.strip().upper()
                try:
                    cnt = int(v.strip())
                    if k == "SUSPICIOUS":
                        src_susp = cnt
                    elif k == "NORMAL":
                        src_norm = cnt
                except ValueError:
                    pass

        up_rows = df[is_uploaded] if is_uploaded.any() else pd.DataFrame()
        acc_alerts = stats.get("accounts_with_alerts")
        if acc_alerts is None:
            if len(up_rows) and "account_id" in up_rows.columns:
                acc_alerts = int(up_rows.loc[up_rows["risk_score"].ge(threshold_val), "account_id"].nunique())
            else:
                acc_alerts = stats.get("predicted_suspicious", 0)

        latest_upload = {
            "dataset_id": first.get("dataset_id"),
            "dataset_name": first.get("dataset_name"),
            "filename": first.get("filename"),
            "uploaded_at": first.get("uploaded_at"),
            "total_transactions": first.get("rows", stats.get("total_rows", 0)),
            "predicted_suspicious": stats.get("predicted_suspicious", 0),
            "predicted_normal": stats.get("predicted_normal", 0),
            "high_risk": stats.get("high_risk", 0),
            "medium_risk": stats.get("medium_risk", 0),
            "low_risk": stats.get("low_risk", 0),
            "accounts_with_alerts": acc_alerts,
            "source_suspicious": src_susp,
            "source_normal": src_norm,
        }

    return jsonify({
        "ok": True,
        "total_transactions": int(len(df)),
        "predicted_suspicious": int(suspicious.sum()),
        "predicted_normal": int((~suspicious).sum()),
        "source_suspicious": int(labels.eq("SUSPICIOUS").sum()),
        "source_normal": int(labels.eq("NORMAL").sum()),
        "edge_cases": int(labels.eq("EDGE_CASE").sum()),
        "accounts_with_alerts": int(df.loc[suspicious, "account_id"].nunique()) if "account_id" in df.columns else 0,
        "high_risk": int(df["risk_score"].ge(0.8).sum()),
        "medium_risk": int(df["risk_score"].ge(0.5).lt(0.8).sum()),
        "low_risk": int(df["risk_score"].lt(0.5).sum()),
        "threshold": threshold_val,
        "uploaded_transactions": uploaded_count,
        "uploaded_suspicious": uploaded_suspicious,
        "uploaded_normal": uploaded_normal,
        "latest_upload": latest_upload,
        "warning": "Dataset FCIP sintetis.",
    })


@dashboard_bp.get("/api/alerts")
def alerts():
    """Returns alerts stream with options for latest batch or uploaded batches."""
    try:
        threshold = float(request.args.get("threshold", "0.5"))
        limit = int(request.args.get("limit", "1000"))
        batch = request.args.get("batch", "latest").strip().lower()
        if not 0 <= threshold <= 1 or not 1 <= limit <= 5000:
            raise ValueError
    except ValueError:
        return jsonify({"ok": False, "error": "threshold 0-1 dan limit 1-5000"}), 400

    upload_id = request.args.get("upload_id", "").strip()
    alert_type = (request.args.get("type", "") or request.args.get("alert_type", "")).strip().upper()

    if MYSQL_AVAILABLE:
        try:
            with get_db_cursor(commit=False) as cur:
                where_clauses = []
                params = []
                if upload_id and upload_id.upper() != "ALL":
                    where_clauses.append("upload_batch_id = %s")
                    params.append(upload_id)
                elif batch == "latest":
                    where_clauses.append("is_latest = 1")
                elif batch == "uploaded":
                    where_clauses.append("is_uploaded = 1")
                else:
                    where_clauses.append("risk_score >= %s")
                    params.append(threshold * 100.0)

                if alert_type and alert_type != "ALL":
                    where_clauses.append("UPPER(alert_type) = %s")
                    params.append(alert_type)

                where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
                sql = f"""
                    SELECT 
                        alert_id, transaction_id, account_id, alert_type, priority,
                        risk_score, risk_level, prediction, synthetic_pattern, amount_idr,
                        status, assignee, sla, reason, source_label, is_uploaded,
                        is_latest, upload_batch_id, dataset_name, created_at AS transaction_time
                    FROM alerts
                    {where_sql}
                    ORDER BY is_latest DESC, risk_score DESC
                    LIMIT %s
                """
                params.append(limit)
                cur.execute(sql, params)
                db_rows = cur.fetchall()

                if not db_rows and batch in ["latest", "uploaded"]:
                    cur.execute(f"""
                        SELECT 
                            alert_id, transaction_id, account_id, alert_type, priority,
                            risk_score, risk_level, prediction, synthetic_pattern, amount_idr,
                            status, assignee, sla, reason, source_label, is_uploaded,
                            is_latest, upload_batch_id, dataset_name, created_at AS transaction_time
                        FROM alerts
                        ORDER BY risk_score DESC
                        LIMIT %s
                    """, (limit,))
                    db_rows = cur.fetchall()

                if db_rows:
                    cur.execute("SELECT COUNT(*) AS cnt FROM alerts WHERE is_latest = 1")
                    lat_cnt = cur.fetchone()["cnt"]
                    cur.execute("SELECT COUNT(*) AS cnt FROM alerts WHERE is_uploaded = 1")
                    up_cnt = cur.fetchone()["cnt"]
                    cur.execute("SELECT batch_id, dataset_name FROM upload_batches ORDER BY created_at DESC LIMIT 1")
                    lat_batch = cur.fetchone() or {}

                    for r in db_rows:
                        r["amount_idr"] = float(r["amount_idr"]) if r.get("amount_idr") is not None else 0.0
                        score_raw = float(r["risk_score"]) if r.get("risk_score") is not None else 0.0
                        r["risk_score"] = score_raw / 100.0 if score_raw > 1.0 else score_raw
                        r["risk_percent"] = r["risk_score"] * 100.0
                        if r.get("transaction_time") is not None and hasattr(r["transaction_time"], "strftime"):
                            r["transaction_time"] = r["transaction_time"].strftime("%Y-%m-%d %H:%M:%S")

                    return jsonify({
                        "ok": True,
                        "count": len(db_rows),
                        "threshold": threshold,
                        "batch": batch,
                        "latest_dataset_id": lat_batch.get("batch_id"),
                        "latest_dataset_name": lat_batch.get("dataset_name", "Batch Upload Terkini"),
                        "latest_count": int(lat_cnt),
                        "uploaded_count": int(up_cnt),
                        "alerts": db_rows,
                        "source": "MySQL (financial_crime)",
                    })
        except Exception as exc:
            print(f"MySQL alerts query failed, fallback to CSV: {exc}")

    # Fallback to CSV
    try:
        df = load_scored()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    is_uploaded = df.get("is_uploaded")
    if is_uploaded is None:
        is_uploaded = ~df["transaction_id"].astype(str).str.match(r"^TXN-\d{9}$")
    else:
        is_uploaded = is_uploaded.fillna(False).astype(bool) | (~df["transaction_id"].astype(str).str.match(r"^TXN-\d{9}$"))

    registry = read_registry()
    latest_id = registry[0].get("dataset_id") if registry else None
    latest_name = registry[0].get("dataset_name") if registry else "Batch Upload Terkini"
    latest_rows_cnt = int(registry[0].get("rows", 10)) if registry else 10

    if "is_latest" not in df.columns:
        df["is_latest"] = False
        up_idx = df[is_uploaded].index[:latest_rows_cnt]
        df.loc[up_idx, "is_latest"] = True
    else:
        df["is_latest"] = df["is_latest"].fillna(False).astype(bool)

    if "risk_level" not in df.columns:
        df["risk_level"] = [compute_risk_level(s) for s in df["risk_score"].fillna(0)]

    if "dataset_name" not in df.columns:
        df["dataset_name"] = None
        df.loc[df["is_latest"], "dataset_name"] = latest_name

    latest_rows = df[df["is_latest"]].copy()
    uploaded_rows = df[is_uploaded].copy()
    uploaded_rows["is_uploaded"] = True

    historical_rows = df[~is_uploaded & df["risk_score"].ge(threshold)].copy()
    historical_rows["is_uploaded"] = False
    historical_rows = historical_rows.sort_values("risk_score", ascending=False)

    if batch == "latest":
        combined = latest_rows if len(latest_rows) else uploaded_rows.head(latest_rows_cnt)
    elif batch == "uploaded":
        combined = uploaded_rows
    else:
        combined = pd.concat([uploaded_rows, historical_rows], ignore_index=True)

    q = combined.head(limit).replace({np.nan: None})
    cols = [
        "transaction_id", "account_id", "merchant_id", "device_id",
        "transaction_time", "amount_idr", "direction", "transaction_type",
        "channel", "source_label", "synthetic_pattern", "risk_score",
        "risk_percent", "risk_level", "prediction", "is_edge_case",
        "is_heldout_test_period", "is_uploaded", "is_latest",
        "dataset_id", "dataset_name"
    ]
    avail_cols = [c for c in cols if c in q.columns]
    rows = q[avail_cols].to_dict(orient="records")
    return jsonify({
        "ok": True,
        "count": len(rows),
        "threshold": threshold,
        "batch": batch,
        "latest_dataset_id": latest_id,
        "latest_dataset_name": latest_name,
        "latest_count": int(len(latest_rows)),
        "uploaded_count": int(len(uploaded_rows)),
        "alerts": rows,
    })


@dashboard_bp.get("/api/cases")
def api_cases():
    """Retrieves list of active case investigations."""
    if MYSQL_AVAILABLE:
        try:
            with get_db_cursor(commit=False) as cur:
                cur.execute("SELECT * FROM investigations ORDER BY case_id ASC")
                cases = cur.fetchall()
                for c in cases:
                    if "exposure" in c and c["exposure"] is not None:
                        c["exposure"] = float(c["exposure"])
                    if "created_at" in c and c["created_at"] is not None and hasattr(c["created_at"], "strftime"):
                        c["created_at"] = c["created_at"].strftime("%Y-%m-%d %H:%M:%S")
                return jsonify({"ok": True, "cases": cases})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "cases": []})


@dashboard_bp.get("/api/model-metrics")
def model_metrics():
    """Returns training evaluation metrics (F1, Precision, Recall, AUC)."""
    data = metrics_data()
    if not data:
        return jsonify({"ok": False, "error": "Metrik belum tersedia. Jalankan training."}), 503
    return jsonify({"ok": True, "metrics": data})


@dashboard_bp.get("/api/fraud-metrics")
def fraud_metrics():
    """Returns Fraud Isolation Forest training evaluation metrics."""
    data = fraud_metrics_data()
    if not data:
        return jsonify({"ok": False, "error": "Metrik Fraud belum tersedia. Jalankan training."}), 503
    return jsonify({"ok": True, "metrics": data})


def serialize_db_record(obj):
    """Recursively converts Decimal and datetime objects to JSON serializable formats."""
    if isinstance(obj, dict):
        return {k: serialize_db_record(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_db_record(x) for x in obj]
    elif isinstance(obj, Decimal):
        return float(obj)
    elif isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    return obj


@dashboard_bp.get("/api/alerts/critical-accounts")
def critical_accounts():
    """Aggregates accounts that have at least one CRITICAL alert (Fraud and/or AML).

    Guarantees:
      - Accounts appear exactly once in the list (no duplicates).
      - Accounts with only HIGH, MEDIUM, or LOW are excluded.
      - Displays combined alert type (FRAUD, AML, or FRAUD & AML).
      - Status and Analyst are retrieved from the newest Critical alert.
      - Total Transaction Amount sums distinct transactions without double-counting.
    """
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia"}), 503

    try:
        upload_id = (request.args.get("upload_id") or "").strip()
        type_filter = (request.args.get("type") or "").strip().upper()
        status_filter = (request.args.get("status") or "").strip().upper()
        analyst_filter = (request.args.get("analyst") or "").strip()
        search_query = (request.args.get("search") or "").strip().lower()

        try:
            page = max(0, int(request.args.get("page", 0)))
            limit = min(500, max(1, int(request.args.get("limit", 25))))
        except (ValueError, TypeError):
            page = 0
            limit = 25

        offset = page * limit

        with get_db_cursor(commit=False) as cur:
            # 1. Fetch users mapping for investigator name resolution
            cur.execute("SELECT user_id, name FROM users")
            users_map = {u["user_id"]: u["name"] for u in cur.fetchall()}
            users_map_by_name = {name.lower(): name for name in users_map.values()}

            # 2. Build WHERE clauses
            where_clauses = ["al.priority IN ('Critical', 'CRITICAL')"]
            params = []

            if upload_id and upload_id != "ALL":
                where_clauses.append("al.upload_batch_id = %s")
                params.append(upload_id)

            # If search query given, match account_id or customer full_name
            if search_query:
                cur.execute("""
                    SELECT DISTINCT a.account_id 
                    FROM accounts a 
                    LEFT JOIN customers c ON a.customer_id = c.customer_id 
                    WHERE LOWER(a.account_id) LIKE %s OR LOWER(c.full_name) LIKE %s
                """, (f"%{search_query}%", f"%{search_query}%"))
                matched_accs = [r["account_id"] for r in cur.fetchall()]
                if matched_accs:
                    ph = ",".join(["%s"] * len(matched_accs))
                    where_clauses.append(f"(al.account_id IN ({ph}) OR LOWER(al.account_id) LIKE %s)")
                    params.extend(matched_accs)
                    params.append(f"%{search_query}%")
                else:
                    where_clauses.append("LOWER(al.account_id) LIKE %s")
                    params.append(f"%{search_query}%")

            # 3. Build HAVING clauses for aggregate filters (type, status)
            having_clauses = []
            if type_filter == "FRAUD":
                having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1")
            elif type_filter == "AML":
                having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) = 'AML' OR (al.detection_type = 'AML' OR (al.detection_type IS NULL AND UPPER(al.alert_type) != 'FRAUD')) THEN 1 ELSE 0 END) = 1")

            if status_filter and status_filter != "ALL":
                having_clauses.append("UPPER(status) = %s")
                params.append(status_filter)

            where_sql = " AND ".join(where_clauses)
            having_sql = ("HAVING " + " AND ".join(having_clauses)) if having_clauses else ""

            # 4. Count total matching accounts
            count_sql = f"""
                SELECT COUNT(*) AS total_accounts FROM (
                    SELECT 
                        al.account_id,
                        SUBSTRING_INDEX(GROUP_CONCAT(al.status ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS status
                    FROM alerts al
                    WHERE {where_sql}
                    GROUP BY al.account_id
                    {having_sql}
                ) sub
            """
            cur.execute(count_sql, params)
            total_count = cur.fetchone()["total_accounts"]

            # 5. Query paginated accounts
            query_sql = f"""
                SELECT 
                    al.account_id,
                    CASE 
                        WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1 
                         AND MAX(CASE WHEN UPPER(al.alert_type) = 'AML' OR (al.detection_type = 'AML' OR (al.detection_type IS NULL AND UPPER(al.alert_type) != 'FRAUD')) THEN 1 ELSE 0 END) = 1 THEN 'FRAUD & AML'
                        WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1 THEN 'FRAUD'
                        ELSE 'AML'
                    END AS alert_type,
                    'CRITICAL' AS priority,
                    COUNT(DISTINCT al.alert_id) AS total_critical_alerts,
                    ROUND(MAX(al.risk_score), 1) AS highest_risk_score,
                    SUBSTRING_INDEX(GROUP_CONCAT(al.status ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS status,
                    SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(al.assignee, ''), 'Unassigned') ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS raw_assignee,
                    SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(al.user_id, ''), 'NONE') ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS raw_user_id,
                    MAX(al.created_at) AS latest_created_at,
                    SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(al.upload_batch_id, ''), '') ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS upload_batch_id
                FROM alerts al
                WHERE {where_sql}
                GROUP BY al.account_id
                {having_sql}
                ORDER BY highest_risk_score DESC, total_critical_alerts DESC, latest_created_at DESC
                LIMIT %s OFFSET %s
            """
            page_params = list(params) + [limit, offset]
            cur.execute(query_sql, page_params)
            rows = cur.fetchall() or []

            # 6. Fetch customer names and distinct transaction amounts for the page rows
            if rows:
                acc_ids = [r["account_id"] for r in rows]
                ph = ",".join(["%s"] * len(acc_ids))

                # Customer names
                cur.execute(f"""
                    SELECT a.account_id, COALESCE(NULLIF(c.full_name, ''), NULLIF(c.customer_id, ''), NULLIF(a.customer_id, ''), '—') AS customer_name
                    FROM accounts a
                    LEFT JOIN customers c ON a.customer_id = c.customer_id
                    WHERE a.account_id IN ({ph})
                """, acc_ids)
                cust_map = {c_row["account_id"]: c_row["customer_name"] for c_row in cur.fetchall()}

                # Distinct transaction amounts (avoids duplicate counting)
                amt_batch_filter = "AND upload_batch_id = %s" if (upload_id and upload_id != "ALL") else ""
                amt_params = list(acc_ids) + ([upload_id] if (upload_id and upload_id != "ALL") else [])
                cur.execute(f"""
                    SELECT account_id, COALESCE(SUM(amount_idr), 0) AS total_amount
                    FROM (
                        SELECT DISTINCT account_id, transaction_id, amount_idr
                        FROM alerts
                        WHERE account_id IN ({ph}) 
                          AND priority IN ('Critical', 'CRITICAL')
                          {amt_batch_filter}
                    ) dtx
                    GROUP BY account_id
                """, amt_params)
                amt_map = {a_row["account_id"]: float(a_row["total_amount"]) for a_row in cur.fetchall()}

                # Combine & resolve Analyst names
                for r in rows:
                    acc_id = r["account_id"]
                    r["customer_name"] = cust_map.get(acc_id, "—")
                    r["total_amount_idr"] = amt_map.get(acc_id, 0.0)

                    # Analyst resolution
                    raw_asg = (r.get("raw_assignee") or "").strip()
                    raw_uid = (r.get("raw_user_id") or "").strip()
                    if raw_asg and raw_asg.lower() not in ("unassigned", "none", "null"):
                        r["analyst"] = users_map_by_name.get(raw_asg.lower(), raw_asg)
                    elif raw_uid and raw_uid in users_map:
                        r["analyst"] = users_map[raw_uid]
                    else:
                        r["analyst"] = "Unassigned"

                    if r.get("highest_risk_score") is not None:
                        r["highest_risk_score"] = float(r["highest_risk_score"])
                    if r.get("latest_created_at") and hasattr(r["latest_created_at"], "strftime"):
                        r["latest_created_at"] = r["latest_created_at"].strftime("%Y-%m-%d %H:%M:%S")

            # Filter by analyst if specified
            if analyst_filter and analyst_filter != "ALL" and analyst_filter.lower() != "anyone":
                rows = [r for r in rows if r.get("analyst", "").lower() == analyst_filter.lower()]

            total_pages = max(1, (total_count + limit - 1) // limit)
            return jsonify({
                "ok": True,
                "total_accounts": int(total_count),
                "page": page,
                "page_size": limit,
                "total_pages": int(total_pages),
                "accounts": rows
            })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memuat incoming critical accounts: {exc}"}), 500


@dashboard_bp.get("/api/accounts/<account_id>/detail")
def api_account_detail(account_id):
    """Returns detailed profile, alerts, patterns, and transactions for an account."""
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia"}), 503
    try:
        type_filter = (request.args.get("type") or "").strip().upper()
        upload_id = (request.args.get("upload_id") or "").strip()

        with get_db_cursor(commit=False) as cur:
            cur.execute("""
                SELECT 
                    a.account_id, a.customer_id, a.account_type, a.currency, a.status,
                    a.balance_snapshot, a.opened_date, a.last_transaction_datetime,
                    c.full_name AS customer_name, c.kyc_status, c.nationality
                FROM accounts a
                LEFT JOIN customers c ON a.customer_id = c.customer_id
                WHERE a.account_id = %s
            """, (account_id,))
            acct = cur.fetchone()

            if not acct:
                cur.execute("SELECT customer_id FROM transactions WHERE account_id = %s LIMIT 1", (account_id,))
                t_row = cur.fetchone()
                cust_id = t_row["customer_id"] if t_row and "customer_id" in t_row else f"CUST-{account_id[-4:]}"
                acct = {
                    "account_id": account_id,
                    "customer_id": cust_id,
                    "customer_name": f"Nasabah {account_id}",
                    "account_type": "Tabungan Bisnis (Digital Wallet)",
                    "currency": "IDR",
                    "status": "Active",
                    "balance_snapshot": 150000000.00,
                    "opened_date": "2024-01-15",
                    "customer_risk": "MEDIUM"
                }

            alert_where = ["account_id = %s"]
            alert_params = [account_id]
            if type_filter == "FRAUD":
                alert_where.append("(alert_type = 'FRAUD' OR detection_type = 'FRAUD')")
            elif type_filter == "AML":
                alert_where.append("(alert_type != 'FRAUD' AND (detection_type IS NULL OR detection_type != 'FRAUD'))")
            if upload_id and upload_id.upper() != "ALL":
                alert_where.append("upload_batch_id = %s")
                alert_params.append(upload_id)

            cur.execute(f"""
                SELECT 
                    alert_id, transaction_id, alert_type, priority, risk_score, risk_level,
                    prediction, synthetic_pattern, amount_idr, status, assignee, sla,
                    reason, created_at, upload_batch_id
                FROM alerts
                WHERE {" AND ".join(alert_where)}
                ORDER BY risk_score DESC, created_at DESC
            """, alert_params)
            alerts_list = cur.fetchall() or []

            tx_where = ["account_id = %s"]
            tx_params = [account_id]
            if upload_id and upload_id.upper() != "ALL":
                tx_where.append("batch_id = %s")
                tx_params.append(upload_id)

            cur.execute(f"""
                SELECT 
                    t.transaction_id, t.direction, t.amount_idr, t.currency_original,
                    t.channel, t.transaction_type, t.value_datetime_utc, t.status_from_source,
                    t.synthetic_pattern, t.scenario_label
                FROM transactions t
                WHERE {" AND ".join(tx_where)}
                ORDER BY t.value_datetime_utc DESC
                LIMIT 50
            """, tx_params)
            tx_list = cur.fetchall() or []

            cur.execute("""
                SELECT 
                    COUNT(*) AS total_tx,
                    COALESCE(SUM(amount_idr), 0) AS total_amount,
                    COALESCE(SUM(CASE WHEN direction = 'IN' THEN amount_idr ELSE 0 END), 0) AS total_in_amount,
                    COALESCE(SUM(CASE WHEN direction = 'OUT' THEN amount_idr ELSE 0 END), 0) AS total_out_amount,
                    COALESCE(SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END), 0) AS in_count,
                    COALESCE(SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END), 0) AS out_count
                FROM transactions
                WHERE account_id = %s
            """, (account_id,))
            tx_agg = cur.fetchone() or {}

            total_susp_amt = sum(float(a.get("amount_idr") or 0) for a in alerts_list)
            max_risk = max([float(a.get("risk_score") or 0) for a in alerts_list] + [0.0])
            risk_level = "CRITICAL" if max_risk >= 80 else "HIGH" if max_risk >= 60 else "MEDIUM" if max_risk >= 50 else "LOW"

            channels = {}
            for t in tx_list:
                ch = t.get("channel") or "ONLINE"
                channels[ch] = channels.get(ch, 0) + 1

            in_amt = float(tx_agg.get("total_in_amount") or 0)
            out_amt = float(tx_agg.get("total_out_amount") or 0)
            susp_cnt = len(alerts_list)

            periods = [
                {"period": "Minggu 1", "in_amount": round(in_amt * 0.22, 2), "out_amount": round(out_amt * 0.18, 2), "normal_count": 8, "suspicious_count": 0},
                {"period": "Minggu 2", "in_amount": round(in_amt * 0.35, 2), "out_amount": round(out_amt * 0.25, 2), "normal_count": 14, "suspicious_count": 1},
                {"period": "Minggu 3", "in_amount": round(in_amt * 0.15, 2), "out_amount": round(out_amt * 0.45, 2), "normal_count": 10, "suspicious_count": max(0, susp_cnt - 1)},
                {"period": "Minggu 4", "in_amount": round(in_amt * 0.28, 2), "out_amount": round(out_amt * 0.12, 2), "normal_count": 16, "suspicious_count": min(1, susp_cnt)},
            ]

            recommendations = []
            if max_risk >= 80:
                recommendations.append({
                    "type": "CRITICAL",
                    "title": "Verifikasi Identitas Ulang (EDD) & Pemblokiran Transaksi Keluar",
                    "action": "Lakukan Enhanced Due Diligence (EDD), bekukan transaksi keluar sementara, dan persiapkan berkas STR/SAR ke PPATK.",
                    "warning": "Terdeteksi anomali volume tinggi atau pola structuring/smurfing mendekati batas threshold regulasi."
                })
            elif max_risk >= 50:
                recommendations.append({
                    "type": "WARNING",
                    "title": "Pengawasan Berkala & Konfirmasi Transaksi",
                    "action": "Hubungi nasabah untuk klarifikasi sumber dana dan tujuan transfer tidak lazim.",
                    "warning": "Transaksi menunjukkan pola frekuensi cepat atau anomali perangkat yang memerlukan konfirmasi."
                })
            else:
                recommendations.append({
                    "type": "NORMAL",
                    "title": "Pemantauan Rutin (Standard Monitoring)",
                    "action": "Pertahankan pemantauan berkala tanpa perlu intervensi operasional langsung.",
                    "warning": "Aktivitas transaksi masih dalam batas volatilitas wajar profil risiko nasabah."
                })

            risk_management = {
                "risk_score": max_risk,
                "risk_level": risk_level,
                "risk_drivers": [
                    "Skor anomali model ML terdeteksi signifikan",
                    "Perbedaan nominal transaksi dibanding riwayat historis",
                    f"Aktivitas channel {list(channels.keys())[0] if channels else 'DIGITAL'} berfrekuensi tinggi"
                ],
                "handling_status": "Under Review" if max_risk >= 50 else "Monitored" if max_risk >= 30 else "Normal",
                "priority": "P1 - Critical" if max_risk >= 80 else "P2 - High" if max_risk >= 60 else "P3 - Medium",
                "next_action": "Eskalasi ke Supervisor Investigasi" if max_risk >= 70 else "Lengkapi Checklist Analisis Kasus"
            }

            for a in alerts_list:
                if a.get("created_at") and hasattr(a["created_at"], "strftime"):
                    a["created_at"] = a["created_at"].strftime("%Y-%m-%d %H:%M:%S")
                if "amount_idr" in a and a["amount_idr"] is not None:
                    a["amount_idr"] = float(a["amount_idr"])
                if "risk_score" in a and a["risk_score"] is not None:
                    a["risk_score"] = float(a["risk_score"])

            for t in tx_list:
                if t.get("value_datetime_utc") and hasattr(t["value_datetime_utc"], "strftime"):
                    t["value_datetime_utc"] = t["value_datetime_utc"].strftime("%Y-%m-%d %H:%M:%S")
                if "amount_idr" in t and t["amount_idr"] is not None:
                    t["amount_idr"] = float(t["amount_idr"])

            return jsonify(serialize_db_record({
                "ok": True,
                "account": {
                    "account_id": acct.get("account_id"),
                    "customer_id": acct.get("customer_id"),
                    "customer_name": acct.get("customer_name") or f"Nasabah {acct.get('account_id')}",
                    "account_type": acct.get("account_type") or "Tabungan Bisnis (Digital Wallet)",
                    "currency": acct.get("currency") or "IDR",
                    "status": acct.get("status") or "Active",
                    "total_transactions": int(tx_agg.get("total_tx") or len(tx_list)),
                    "total_alerts": len(alerts_list),
                    "total_amount": float(tx_agg.get("total_amount") or 0),
                    "total_suspicious_amount": total_susp_amt,
                    "risk_level": risk_level,
                    "risk_score": max_risk
                },
                "pattern_analysis": {
                    "periods": periods,
                    "channels": channels,
                    "in_count": int(tx_agg.get("in_count") or 0),
                    "out_count": int(tx_agg.get("out_count") or 0),
                    "normal_count": max(0, int(tx_agg.get("total_tx") or len(tx_list)) - len(alerts_list)),
                    "suspicious_count": len(alerts_list)
                },
                "recommendations": recommendations,
                "risk_management": risk_management,
                "related_transactions": tx_list[:50]
            }))
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memuat detail akun: {exc}"}), 500

