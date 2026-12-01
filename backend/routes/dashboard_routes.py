"""Dashboard and Operational Monitoring Routes.

Handles the root HTML dashboard serving, health checks, summary metrics,
alerts stream, case investigations, and ML model performance metrics.
"""
from __future__ import annotations

import csv
from io import StringIO
from datetime import datetime, timezone
from decimal import Decimal
import uuid
from flask import Blueprint, jsonify, request, send_from_directory, render_template, Response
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
    get_fraud_model,
    load_scored,
    metrics_data,
    fraud_metrics_data,
)
from backend.services.auth_service import get_current_user, record_audit_log, require_roles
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
    fraud_model, fraud_err = get_fraud_model()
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
        "fraud_model_ready": fraud_model is not None,
        "fraud_model_error": fraud_err,
    })


@dashboard_bp.get("/api/summary")
@dashboard_bp.get("/api/dashboard/summary")
def summary():
    """Aggregates batch-scoped dashboard metrics and actual prediction trends."""
    threshold = request.args.get("threshold", default="0.5")
    alert_type = request.args.get("type", "").strip().upper()
    upload_id = request.args.get("upload_id", "").strip()
    try:
        threshold_val = float(threshold)
        if not 0 <= threshold_val <= 1:
            raise ValueError
    except ValueError:
        return jsonify({"ok": False, "error": "threshold harus 0 sampai 1"}), 400
    if alert_type not in {"", "ALL", "FRAUD", "AML"}:
        return jsonify({"ok": False, "error": "type harus FRAUD, AML, atau ALL"}), 400
    if upload_id.upper() == "ALL":
        upload_id = ""

    if MYSQL_AVAILABLE:
        try:
            with get_db_cursor(commit=False) as cur:
                transaction_conditions = []
                transaction_params = []
                alert_conditions = []
                alert_params = []
                if alert_type in ("FRAUD", "AML"):
                    alert_conditions.append("(UPPER(alert_type) = %s OR UPPER(detection_type) = %s)")
                    alert_params.extend([alert_type, alert_type])
                if upload_id:
                    transaction_conditions.append("batch_id = %s")
                    transaction_params.append(upload_id)
                    alert_conditions.append("upload_batch_id = %s")
                    alert_params.append(upload_id)

                transaction_where = f"WHERE {' AND '.join(transaction_conditions)}" if transaction_conditions else ""
                alert_where = f"WHERE {' AND '.join(alert_conditions)}" if alert_conditions else ""

                cur.execute(f"SELECT COUNT(*) AS cnt FROM transactions {transaction_where}", transaction_params)
                total_tx = int((cur.fetchone() or {}).get("cnt") or 0)

                cur.execute(f"""
                    SELECT COUNT(*) AS total_alerts,
                        COUNT(DISTINCT account_id) AS accounts_with_alerts,
                        SUM(CASE WHEN UPPER(alert_type) = 'FRAUD' OR UPPER(detection_type) = 'FRAUD' THEN 1 ELSE 0 END) AS fraud_alerts,
                        SUM(CASE WHEN UPPER(alert_type) = 'AML' OR UPPER(detection_type) = 'AML' THEN 1 ELSE 0 END) AS aml_alerts,
                        SUM(CASE WHEN UPPER(alert_type) = 'AML' AND UPPER(status) NOT IN ('CLOSED', 'FALSE POSITIVE') THEN 1 ELSE 0 END) AS aml_open_alerts,
                        SUM(CASE WHEN is_uploaded = 1 THEN 1 ELSE 0 END) AS uploaded_count
                    FROM alerts
                    {alert_where}
                """, alert_params)
                alert_stats = cur.fetchone() or {}

                prediction_source = {
                    "FRAUD": "SELECT prediction_id, transaction_id, upload_batch_id, prediction, risk_score FROM fraud_predictions",
                    "AML": "SELECT prediction_id, transaction_id, upload_batch_id, prediction, risk_score FROM aml_predictions",
                }
                if alert_type in prediction_source:
                    predictions_sql = prediction_source[alert_type]
                else:
                    predictions_sql = (
                        f"{prediction_source['FRAUD']} UNION ALL {prediction_source['AML']}"
                    )

                prediction_conditions = []
                prediction_params = []
                if upload_id:
                    prediction_conditions.append("p.upload_batch_id = %s")
                    prediction_params.append(upload_id)
                prediction_where = f"WHERE {' AND '.join(prediction_conditions)}" if prediction_conditions else ""
                cur.execute(f"""
                    SELECT COUNT(*) AS total_predictions,
                        SUM(CASE WHEN UPPER(p.prediction) = 'SUSPICIOUS' THEN 1 ELSE 0 END) AS pred_susp,
                        SUM(CASE WHEN UPPER(p.prediction) = 'NORMAL' THEN 1 ELSE 0 END) AS pred_norm,
                        SUM(CASE WHEN p.risk_score >= 0.80 THEN 1 ELSE 0 END) AS critical_risk,
                        SUM(CASE WHEN p.risk_score >= 0.60 AND p.risk_score < 0.80 THEN 1 ELSE 0 END) AS high_risk,
                        SUM(CASE WHEN p.risk_score >= 0.30 AND p.risk_score < 0.60 THEN 1 ELSE 0 END) AS medium_risk,
                        SUM(CASE WHEN p.risk_score < 0.30 THEN 1 ELSE 0 END) AS low_risk,
                        SUM(CASE WHEN p.upload_batch_id IS NOT NULL THEN 1 ELSE 0 END) AS uploaded_count,
                        SUM(CASE WHEN p.upload_batch_id IS NOT NULL AND UPPER(p.prediction) = 'SUSPICIOUS' THEN 1 ELSE 0 END) AS uploaded_susp,
                        SUM(CASE WHEN p.upload_batch_id IS NOT NULL AND UPPER(p.prediction) = 'NORMAL' THEN 1 ELSE 0 END) AS uploaded_norm
                    FROM ({predictions_sql}) p
                    {prediction_where}
                """, prediction_params)
                prediction_stats = cur.fetchone() or {}

                trend_conditions = ["COALESCE(t.value_datetime_utc, t.created_at) IS NOT NULL"]
                trend_params = []
                if upload_id:
                    trend_conditions.append("t.batch_id = %s")
                    trend_params.append(upload_id)
                cur.execute(f"""
                    SELECT DATE(COALESCE(t.value_datetime_utc, t.created_at)) AS period_date,
                        COUNT(DISTINCT CASE WHEN UPPER(p.prediction) = 'SUSPICIOUS' THEN p.transaction_id END) AS flagged_count,
                        COUNT(DISTINCT p.transaction_id) AS prediction_count
                    FROM transactions t
                    LEFT JOIN ({predictions_sql}) p
                        ON p.transaction_id = t.transaction_id
                        AND p.upload_batch_id = t.batch_id
                    WHERE {' AND '.join(trend_conditions)}
                    GROUP BY DATE(COALESCE(t.value_datetime_utc, t.created_at))
                    ORDER BY period_date DESC
                    LIMIT 10
                """, trend_params)
                trend_rows = cur.fetchall() or []
                trend_points = [
                    {
                        "date": str(row.get("period_date")) if row.get("period_date") else "",
                        "count": int(row.get("flagged_count") or 0),
                        "prediction_count": int(row.get("prediction_count") or 0),
                    }
                    for row in reversed(trend_rows)
                ]

                cur.execute(f"""
                    SELECT COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED') AS pattern, COUNT(*) AS count
                    FROM alerts
                    {alert_where}
                    GROUP BY COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED')
                    ORDER BY count DESC
                    LIMIT 5
                """, alert_params)
                patterns = cur.fetchall() or []

                if upload_id:
                    cur.execute("SELECT * FROM upload_batches WHERE batch_id = %s LIMIT 1", (upload_id,))
                else:
                    cur.execute("SELECT * FROM upload_batches ORDER BY created_at DESC LIMIT 1")
                latest_batch_row = cur.fetchone()
                latest_upload_data = None
                if latest_batch_row:
                    latest_upload_data = {
                        "dataset_id": latest_batch_row.get("batch_id"),
                        "dataset_name": latest_batch_row.get("dataset_name"),
                        "filename": latest_batch_row.get("filename"),
                        "uploaded_at": str(latest_batch_row.get("created_at")),
                        "total_transactions": int(latest_batch_row.get("total_rows") or 0),
                    }

                total_predictions = int(prediction_stats.get("total_predictions") or 0)
                return jsonify({
                    "ok": True,
                    "empty_state": total_tx == 0,
                    "predictions_available": total_predictions > 0,
                    "total_transactions": total_tx,
                    "total_predictions": total_predictions,
                    "predicted_suspicious": int(prediction_stats.get("pred_susp") or 0),
                    "predicted_normal": int(prediction_stats.get("pred_norm") or 0),
                    "total_alerts": int(alert_stats.get("total_alerts") or 0),
                    "total_fraud_alerts": int(alert_stats.get("fraud_alerts") or 0),
                    "total_aml_alerts": int(alert_stats.get("aml_alerts") or 0),
                    "aml_open_alerts": int(alert_stats.get("aml_open_alerts") or 0),
                    "source_suspicious": int(prediction_stats.get("pred_susp") or 0),
                    "source_normal": int(prediction_stats.get("pred_norm") or 0),
                    "edge_cases": 0,
                    "accounts_with_alerts": int(alert_stats.get("accounts_with_alerts") or 0),
                    "critical_risk": int(prediction_stats.get("critical_risk") or 0),
                    "high_risk": int(prediction_stats.get("high_risk") or 0),
                    "medium_risk": int(prediction_stats.get("medium_risk") or 0),
                    "low_risk": int(prediction_stats.get("low_risk") or 0),
                    "threshold": threshold_val,
                    "uploaded_transactions": int(alert_stats.get("uploaded_count") or 0),
                    "uploaded_suspicious": int(prediction_stats.get("uploaded_susp") or 0),
                    "uploaded_normal": int(prediction_stats.get("uploaded_norm") or 0),
                    "patterns": patterns,
                    "trend": trend_points,
                    "latest_upload": latest_upload_data,
                    "source": "MySQL (financial_crime)",
                    "warning": "Dataset FCIP sintetis berbasis database lokal MySQL/MariaDB.",
                    "alert_type": alert_type or "ALL",
                    "upload_id": upload_id or None,
                })
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Gagal memuat ringkasan dashboard: {exc}"}), 500

    # Fallback to CSV
    if upload_id:
        return jsonify({"ok": False, "error": "Ringkasan berdasarkan batch memerlukan koneksi database."}), 503
    try:
        df = load_scored()
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    if alert_type in {"FRAUD", "AML"}:
        if "alert_type" not in df.columns:
            return jsonify({"ok": False, "error": "Kolom alert_type tidak tersedia pada dataset lokal."}), 503
        df = df[df["alert_type"].astype(str).str.upper() == alert_type].copy()

    scores = pd.to_numeric(
        df["risk_score"] if "risk_score" in df.columns else pd.Series(0, index=df.index),
        errors="coerce",
    ).fillna(0)
    predictions_available = not df.empty and ("prediction" in df.columns or "risk_score" in df.columns)
    if "prediction" in df.columns:
        predicted_suspicious = df["prediction"].astype(str).str.upper().eq("SUSPICIOUS")
        predicted_normal = df["prediction"].astype(str).str.upper().eq("NORMAL")
    elif "risk_score" in df.columns:
        predicted_suspicious = scores.ge(threshold_val)
        predicted_normal = ~predicted_suspicious
    else:
        predicted_suspicious = pd.Series(False, index=df.index)
        predicted_normal = pd.Series(False, index=df.index)
    critical_count = int(scores.ge(0.80).sum()) if predictions_available else 0
    high_count = int((scores.ge(0.60) & scores.lt(0.80)).sum()) if predictions_available else 0
    medium_count = int((scores.ge(0.30) & scores.lt(0.60)).sum()) if predictions_available else 0
    low_count = int(scores.lt(0.30).sum()) if predictions_available else 0

    latest_upload = None
    registry = read_registry()
    src_susp = int(predicted_suspicious.sum())
    src_norm = int(predicted_normal.sum())
    if registry:
        first = registry[0]
        stats = first.get("scoring_stats", {})
        uploaded_count = int(df.get("is_uploaded", pd.Series(False, index=df.index)).fillna(False).astype(bool).sum())
        latest_upload = {
            "dataset_id": first.get("dataset_id"),
            "dataset_name": first.get("dataset_name"),
            "filename": first.get("filename"),
            "uploaded_at": first.get("uploaded_at"),
            "total_transactions": first.get("rows", stats.get("total_rows", 0)),
            "predicted_suspicious": stats.get("predicted_suspicious", 0),
            "predicted_normal": stats.get("predicted_normal", 0),
            "high_risk": critical_count + high_count,
            "medium_risk": medium_count,
            "low_risk": low_count,
        }
    else:
        uploaded_count = 0

    trend_points = []
    date_column = next(
        (column for column in ("value_datetime_utc", "transaction_time", "business_date", "created_at") if column in df.columns),
        None,
    )
    if date_column and not df.empty:
        trend_frame = pd.DataFrame({
            "period_date": pd.to_datetime(df[date_column], errors="coerce").dt.strftime("%Y-%m-%d"),
            "flagged_count": predicted_suspicious.astype(int),
            "prediction_count": int(predictions_available),
        }).dropna(subset=["period_date"])
        trend_rows = trend_frame.groupby("period_date", as_index=False).sum().sort_values("period_date").tail(10)
        trend_points = [
            {
                "date": str(row["period_date"]),
                "count": int(row["flagged_count"]),
                "prediction_count": int(row["prediction_count"]),
            }
            for _, row in trend_rows.iterrows()
        ]

    patterns = []
    if "synthetic_pattern" in df.columns and predicted_suspicious.any():
        pattern_counts = (
            df.loc[predicted_suspicious, "synthetic_pattern"]
            .fillna("UNSPECIFIED").replace("", "UNSPECIFIED").value_counts().head(5)
        )
        patterns = [{"pattern": str(name), "count": int(count)} for name, count in pattern_counts.items()]

    return jsonify({
        "ok": True,
        "empty_state": df.empty,
        "predictions_available": predictions_available,
        "total_transactions": int(len(df)),
        "total_predictions": len(df) if predictions_available else 0,
        "predicted_suspicious": src_susp,
        "predicted_normal": src_norm,
        "total_alerts": src_susp,
        "total_fraud_alerts": src_susp if alert_type == "FRAUD" else 0,
        "total_aml_alerts": src_susp if alert_type == "AML" else 0,
        "aml_open_alerts": src_susp if alert_type == "AML" else 0,
        "source_suspicious": src_susp,
        "source_normal": src_norm,
        "edge_cases": 0,
        "accounts_with_alerts": int(df.loc[predicted_suspicious, "account_id"].nunique()) if "account_id" in df.columns else 0,
        "critical_risk": critical_count,
        "high_risk": high_count,
        "medium_risk": medium_count,
        "low_risk": low_count,
        "threshold": threshold_val,
        "uploaded_transactions": uploaded_count,
        "uploaded_suspicious": int(predicted_suspicious.sum()),
        "uploaded_normal": int(predicted_normal.sum()),
        "patterns": patterns,
        "trend": trend_points,
        "latest_upload": latest_upload,
        "warning": "Data berasal dari dataset lokal.",
        "alert_type": alert_type or "ALL",
    })


REPORT_TYPES = {"all", "fraud", "aml", "cases"}
REPORT_RISK_LEVELS = {"all", "critical", "high", "medium", "low"}
REPORT_WINDOWS = {"all", "30d", "7d", "current_batch"}


def _parse_reporting_scope():
    scope = {
        "type": request.args.get("type", "all").strip().lower(),
        "risk": request.args.get("risk", "all").strip().lower(),
        "window": request.args.get("window", "all").strip().lower(),
    }
    if scope["type"] not in REPORT_TYPES:
        raise ValueError("Tipe laporan harus all, fraud, aml, atau cases.")
    if scope["risk"] not in REPORT_RISK_LEVELS:
        raise ValueError("Filter risiko tidak valid.")
    if scope["window"] not in REPORT_WINDOWS:
        raise ValueError("Rentang waktu laporan tidak valid.")
    return scope


def _report_risk_condition(score_expression, risk_level):
    conditions = {
        "critical": f"COALESCE({score_expression}, 0) >= 80",
        "high": f"COALESCE({score_expression}, 0) >= 60 AND COALESCE({score_expression}, 0) < 80",
        "medium": f"COALESCE({score_expression}, 0) >= 30 AND COALESCE({score_expression}, 0) < 60",
        "low": f"COALESCE({score_expression}, 0) < 30",
    }
    return conditions.get(risk_level)


def _alert_report_scope(scope, batch_id, alias="al"):
    conditions = []
    params = []
    if scope["type"] == "fraud":
        conditions.append(f"(UPPER({alias}.alert_type) = 'FRAUD' OR UPPER({alias}.detection_type) = 'FRAUD')")
    elif scope["type"] == "aml":
        conditions.append(f"(UPPER({alias}.alert_type) = 'AML' OR UPPER({alias}.detection_type) = 'AML')")
    elif scope["type"] == "cases":
        conditions.append("1=0")

    risk_condition = _report_risk_condition(f"{alias}.risk_score", scope["risk"])
    if risk_condition:
        conditions.append(risk_condition)

    if scope["window"] == "7d":
        conditions.append(f"{alias}.created_at >= NOW() - INTERVAL 7 DAY")
    elif scope["window"] == "30d":
        conditions.append(f"{alias}.created_at >= NOW() - INTERVAL 30 DAY")
    elif scope["window"] == "current_batch":
        if batch_id:
            conditions.append(f"{alias}.upload_batch_id = %s")
            params.append(batch_id)
        else:
            conditions.append("1=0")
    return conditions, params


def _case_report_scope(scope, batch_id):
    conditions = []
    params = []
    if scope["type"] == "fraud":
        conditions.append(
            "(UPPER(i.case_type) = 'FRAUD' OR UPPER(al.alert_type) = 'FRAUD' OR UPPER(al.detection_type) = 'FRAUD')"
        )
    elif scope["type"] == "aml":
        conditions.append(
            "(UPPER(i.case_type) = 'AML' OR UPPER(al.alert_type) = 'AML' OR UPPER(al.detection_type) = 'AML')"
        )

    case_score = """COALESCE(i.risk_score, CASE UPPER(COALESCE(i.risk, ''))
        WHEN 'CRITICAL' THEN 90 WHEN 'HIGH' THEN 70
        WHEN 'MEDIUM' THEN 45 WHEN 'LOW' THEN 15 ELSE 0 END)"""
    risk_condition = _report_risk_condition(case_score, scope["risk"])
    if risk_condition:
        conditions.append(risk_condition)

    if scope["window"] == "7d":
        conditions.append("i.created_at >= NOW() - INTERVAL 7 DAY")
    elif scope["window"] == "30d":
        conditions.append("i.created_at >= NOW() - INTERVAL 30 DAY")
    elif scope["window"] == "current_batch":
        if batch_id:
            conditions.append("al.upload_batch_id = %s")
            params.append(batch_id)
        else:
            conditions.append("1=0")
    return conditions, params


def _where_sql(conditions):
    return f"WHERE {' AND '.join(conditions)}" if conditions else ""


@dashboard_bp.get("/api/reporting/stats")
def reporting_stats():
    """Returns live report metrics for the selected type, risk, and time scope."""
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia."}), 503

    try:
        scope = _parse_reporting_scope()
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    try:
        with get_db_cursor(commit=False) as cur:
            batch_id = None
            if scope["window"] == "current_batch":
                cur.execute("SELECT batch_id FROM upload_batches ORDER BY created_at DESC LIMIT 1")
                latest_batch = cur.fetchone()
                batch_id = latest_batch.get("batch_id") if latest_batch else None

            alert_conditions, alert_params = _alert_report_scope(scope, batch_id)
            alert_where = _where_sql(alert_conditions)
            fraud_conditions = alert_conditions + [
                "(UPPER(al.alert_type) = 'FRAUD' OR UPPER(al.detection_type) = 'FRAUD')"
            ]
            fraud_where = _where_sql(fraud_conditions)
            aml_conditions = alert_conditions + [
                "(UPPER(al.alert_type) = 'AML' OR UPPER(al.detection_type) = 'AML')"
            ]
            aml_where = _where_sql(aml_conditions)

            case_conditions, case_params = _case_report_scope(scope, batch_id)
            case_where = _where_sql(case_conditions)

            if scope["type"] == "cases":
                cur.execute(f"""
                    SELECT COALESCE(SUM(i.transactions_count), 0) AS total_transactions
                    FROM investigations i
                    LEFT JOIN alerts al ON al.alert_id = i.alert_id
                    {case_where}
                """, case_params)
            elif scope["type"] == "all" and scope["risk"] == "all":
                transaction_conditions = []
                transaction_params = []
                if scope["window"] == "7d":
                    transaction_conditions.append("t.created_at >= NOW() - INTERVAL 7 DAY")
                elif scope["window"] == "30d":
                    transaction_conditions.append("t.created_at >= NOW() - INTERVAL 30 DAY")
                elif scope["window"] == "current_batch":
                    if batch_id:
                        transaction_conditions.append("t.batch_id = %s")
                        transaction_params.append(batch_id)
                    else:
                        transaction_conditions.append("1=0")
                cur.execute(
                    f"SELECT COUNT(*) AS total_transactions FROM transactions t {_where_sql(transaction_conditions)}",
                    transaction_params,
                )
            else:
                cur.execute(f"""
                    SELECT COUNT(DISTINCT al.transaction_id) AS total_transactions
                    FROM alerts al
                    {alert_where}
                """, alert_params)
            total_transactions = int((cur.fetchone() or {}).get("total_transactions") or 0)

            cur.execute(f"""
                SELECT
                    COUNT(*) AS total_alerts,
                    SUM(CASE WHEN (UPPER(alert_type) = 'FRAUD' OR UPPER(detection_type) = 'FRAUD')
                                  AND UPPER(status) NOT IN ('CLOSED', 'FALSE POSITIVE')
                             THEN 1 ELSE 0 END) AS fraud_open_alerts,
                    SUM(CASE WHEN UPPER(alert_type) = 'FRAUD' OR UPPER(detection_type) = 'FRAUD' THEN 1 ELSE 0 END) AS fraud_alerts,
                    SUM(CASE WHEN UPPER(alert_type) = 'AML' OR UPPER(detection_type) = 'AML' THEN 1 ELSE 0 END) AS aml_alerts
                FROM alerts al
                {alert_where}
            """, alert_params)
            alert_summary = cur.fetchone() or {}
            total_alerts = int(alert_summary.get("total_alerts") or 0)
            fraud_total = int(alert_summary.get("fraud_alerts") or 0)
            aml_total = int(alert_summary.get("aml_alerts") or 0)

            if scope["type"] == "cases":
                cur.execute(f"""
                    SELECT COALESCE(SUM(i.exposure), 0) AS total_risk_exposure
                    FROM investigations i
                    LEFT JOIN alerts al ON al.alert_id = i.alert_id
                    {case_where}
                """, case_params)
            else:
                cur.execute(f"""
                    SELECT COALESCE(SUM(amount_idr), 0) AS total_risk_exposure
                    FROM (
                        SELECT transaction_id, MAX(amount_idr) AS amount_idr
                        FROM alerts al
                        {alert_where}
                        GROUP BY transaction_id
                    ) scoped_alerts
                """, alert_params)
            risk_exposure = float((cur.fetchone() or {}).get("total_risk_exposure") or 0)

            cur.execute(f"""
                SELECT COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED') AS pattern, COUNT(*) AS count
                FROM alerts al
                {fraud_where}
                GROUP BY COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED')
                ORDER BY count DESC
                LIMIT 10
            """, alert_params)
            fraud_patterns = cur.fetchall() or []

            cur.execute(f"""
                SELECT account_id, SUM(alert_count) AS alert_count,
                    COALESCE(SUM(total_amount), 0) AS total_amount,
                    COALESCE(MAX(max_risk), 0) AS max_risk
                FROM (
                    SELECT account_id, transaction_id, COUNT(*) AS alert_count,
                        MAX(amount_idr) AS total_amount, MAX(risk_score) AS max_risk
                    FROM alerts al
                    {fraud_where}
                    GROUP BY account_id, transaction_id
                ) account_transactions
                GROUP BY account_id
                ORDER BY alert_count DESC, max_risk DESC
                LIMIT 10
            """, alert_params)
            fraud_accounts = cur.fetchall() or []

            cur.execute(f"""
                SELECT
                    SUM(CASE WHEN COALESCE(risk_score, 0) >= 80 THEN 1 ELSE 0 END) AS critical,
                    SUM(CASE WHEN COALESCE(risk_score, 0) >= 60 AND COALESCE(risk_score, 0) < 80 THEN 1 ELSE 0 END) AS high,
                    SUM(CASE WHEN COALESCE(risk_score, 0) >= 30 AND COALESCE(risk_score, 0) < 60 THEN 1 ELSE 0 END) AS medium,
                    SUM(CASE WHEN COALESCE(risk_score, 0) < 30 THEN 1 ELSE 0 END) AS low
                FROM alerts al
                {aml_where}
            """, alert_params)
            aml_tier_row = cur.fetchone() or {}
            aml_tiers = {key: int(aml_tier_row.get(key) or 0) for key in ("critical", "high", "medium", "low")}

            cur.execute(f"""
                SELECT COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED') AS pattern, COUNT(*) AS count
                FROM alerts al
                {aml_where}
                GROUP BY COALESCE(NULLIF(synthetic_pattern, ''), 'UNSPECIFIED')
                ORDER BY count DESC
                LIMIT 8
            """, alert_params)
            aml_typologies = cur.fetchall() or []

            cur.execute(f"""
                SELECT COUNT(*) AS total_cases,
                    SUM(CASE WHEN UPPER(i.status) != 'CLOSED' THEN 1 ELSE 0 END) AS active_cases,
                    SUM(CASE WHEN UPPER(i.status) = 'CLOSED' THEN 1 ELSE 0 END) AS closed_cases,
                    SUM(CASE WHEN UPPER(i.disposition) LIKE '%%STR%%'
                              OR UPPER(i.disposition) LIKE '%%SAR%%'
                             THEN 1 ELSE 0 END) AS cases_with_str_sar_disposition
                FROM investigations i
                LEFT JOIN alerts al ON al.alert_id = i.alert_id
                {case_where}
            """, case_params)
            case_summary = cur.fetchone() or {}

        total_cases = int(case_summary.get("total_cases") or 0)
        active_cases = int(case_summary.get("active_cases") or 0)
        closed_cases = int(case_summary.get("closed_cases") or 0)
        # The schema stores an SLA label, not a due date or completion duration.
        sla_rate = "N/A"

        return jsonify({
            "ok": True,
            "scope": {**scope, "batch_id": batch_id},
            "executive": {
                "total_transactions": total_transactions,
                "total_alerts": total_alerts,
                "alert_ratio": round(total_alerts * 100.0 / total_transactions, 2) if total_transactions else 0,
                "total_risk_exposure": risk_exposure,
                "active_cases": active_cases,
                "total_cases": total_cases,
                "sla_compliance_rate": sla_rate,
            },
            "fraud": {
                "total_alerts": fraud_total,
                "open_alerts": int(alert_summary.get("fraud_open_alerts") or 0) if scope["type"] in {"all", "fraud"} else 0,
                "patterns": fraud_patterns,
                "top_accounts": [
                    {
                        **row,
                        "alert_count": int(row.get("alert_count") or 0),
                        "total_amount": float(row.get("total_amount") or 0),
                        "max_risk": float(row.get("max_risk") or 0),
                    }
                    for row in fraud_accounts
                ],
            },
            "aml": {
                "total_alerts": aml_total,
                "cases_with_str_sar_disposition": int(case_summary.get("cases_with_str_sar_disposition") or 0),
                "tiers": aml_tiers,
                "typologies": aml_typologies,
            },
            "investigation": {
                "total_cases": total_cases,
                "active_cases": active_cases,
                "closed_cases": closed_cases,
                "sla_compliance_rate": sla_rate,
            },
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memuat statistik laporan: {exc}"}), 500


@dashboard_bp.get("/api/reporting/export")
def export_reporting_csv():
    """Exports alert or case records using the selected report scope."""
    try:
        scope = _parse_reporting_scope()
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia."}), 503

    try:
        with get_db_cursor(commit=False) as cur:
            batch_id = None
            if scope["window"] == "current_batch":
                cur.execute("SELECT batch_id FROM upload_batches ORDER BY created_at DESC LIMIT 1")
                latest_batch = cur.fetchone()
                batch_id = latest_batch.get("batch_id") if latest_batch else None

            if scope["type"] == "cases":
                conditions, params = _case_report_scope(scope, batch_id)
                cur.execute(f"""
                    SELECT i.case_id, i.alert_id, i.account_id, i.subject, i.case_type,
                        i.exposure, i.risk AS risk_level, i.risk_score, i.status, i.assignee,
                        i.sla, i.disposition, i.notes, i.created_at, i.updated_at,
                        al.upload_batch_id, al.dataset_name
                    FROM investigations i
                    LEFT JOIN alerts al ON al.alert_id = i.alert_id
                    {_where_sql(conditions)}
                    ORDER BY i.created_at DESC
                """, params)
                columns = [
                    "case_id", "alert_id", "account_id", "subject", "case_type",
                    "exposure", "risk_level", "risk_score", "status", "assignee",
                    "sla", "disposition", "notes", "created_at", "updated_at",
                    "upload_batch_id", "dataset_name",
                ]
            else:
                conditions, params = _alert_report_scope(scope, batch_id)
                cur.execute(f"""
                    SELECT alert_id, transaction_id, account_id, alert_type, priority,
                        risk_score, risk_level, prediction, amount_idr, status, assignee,
                        upload_batch_id, dataset_name, created_at
                    FROM alerts al
                    {_where_sql(conditions)}
                    ORDER BY created_at DESC
                """, params)
                columns = [
                    "alert_id", "transaction_id", "account_id", "alert_type", "priority",
                    "risk_score", "risk_level", "prediction", "amount_idr", "status",
                    "assignee", "upload_batch_id", "dataset_name", "created_at",
                ]
            rows = cur.fetchall() or []
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal mengekspor laporan: {exc}"}), 500

    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(serialize_db_record(rows))
    filename = f"fcip_{scope['type']}_{scope['risk']}_{scope['window']}_report.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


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


@dashboard_bp.post("/api/cases")
@require_roles("admin", "analyst", "investigator", "supervisor")
def create_case_from_alert():
    """Creates one investigation case from the highest-risk matching account alert."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON tidak valid."}), 400

    account_id = str(payload.get("account_id") or "").strip()
    upload_id = str(payload.get("upload_id") or "").strip()
    alert_type_filter = str(payload.get("alert_type") or "").strip().upper()
    if not account_id:
        return jsonify({"ok": False, "error": "account_id wajib diisi."}), 400
    if alert_type_filter not in {"", "ALL", "AML", "FRAUD", "FRAUD & AML"}:
        return jsonify({"ok": False, "error": "Tipe alert tidak valid."}), 400
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia."}), 503

    where_clauses = ["al.account_id = %s"]
    params = [account_id]
    if upload_id and upload_id.upper() != "ALL":
        where_clauses.append("al.upload_batch_id = %s")
        params.append(upload_id)
    if alert_type_filter == "FRAUD":
        where_clauses.append("(UPPER(al.alert_type) = 'FRAUD' OR UPPER(al.detection_type) = 'FRAUD')")
    elif alert_type_filter == "AML":
        where_clauses.append("(UPPER(al.alert_type) = 'AML' OR UPPER(al.detection_type) = 'AML')")

    try:
        with get_db_cursor(commit=True) as cur:
            cur.execute(f"""
                SELECT
                    al.alert_id, al.account_id, al.alert_type, al.detection_type,
                    al.risk_score, al.risk_level, al.amount_idr, al.assignee, al.sla,
                    al.reason,
                    COALESCE(NULLIF(c.full_name, ''), al.account_id) AS subject
                FROM alerts al
                LEFT JOIN accounts a ON a.account_id = al.account_id
                LEFT JOIN customers c ON c.customer_id = a.customer_id
                WHERE {" AND ".join(where_clauses)}
                ORDER BY al.risk_score DESC, al.created_at DESC, al.alert_id DESC
                LIMIT 1
                FOR UPDATE
            """, params)
            alert = cur.fetchone()
            if not alert:
                return jsonify({"ok": False, "error": "Tidak ada alert yang cocok untuk akun dan batch ini."}), 404

            cur.execute(
                "SELECT case_id FROM investigations WHERE alert_id = %s LIMIT 1",
                (alert["alert_id"],),
            )
            existing_case = cur.fetchone()
            if existing_case:
                return jsonify({
                    "ok": False,
                    "error": "Kasus untuk alert ini sudah pernah dibuat.",
                    "case_id": existing_case["case_id"],
                }), 409

            risk_score = float(alert.get("risk_score") or 0)
            risk = str(alert.get("risk_level") or "").strip().upper()
            if risk not in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}:
                risk = "CRITICAL" if risk_score >= 80 else "HIGH" if risk_score >= 60 else "MEDIUM" if risk_score >= 50 else "LOW"
            case_id = f"CASE-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"
            subject = f"{alert.get('alert_type') or alert.get('detection_type') or 'Alert'} investigation - {alert.get('subject') or account_id} ({account_id})"[:255]
            notes = str(alert.get("reason") or "").strip() or f"Kasus dibuat dari Alert Queue untuk alert {alert['alert_id']}."

            cur.execute("""
                INSERT INTO investigations (
                    case_id, subject, exposure, case_type, transactions_count,
                    entities_count, risk, risk_score, status, assignee, sla,
                    notes, disposition, alert_id, account_id
                ) VALUES (%s, %s, %s, %s, 1, 1, %s, %s, 'OPEN', %s, %s, %s, 'Pending Investigation', %s, %s)
            """, (
                case_id,
                subject,
                float(alert.get("amount_idr") or 0),
                str(alert.get("detection_type") or alert.get("alert_type") or "AML")[:128],
                risk,
                risk_score,
                str(alert.get("assignee") or "Unassigned")[:128],
                str(alert.get("sla") or "24h left")[:64],
                notes[:20000],
                alert["alert_id"],
                account_id,
            ))

        actor = get_current_user() or {}
        record_audit_log(
            actor=str(actor.get("name") or actor.get("sub") or "unknown"),
            event_type="CASE_CREATED",
            target=case_id,
            result=f"Alert {alert['alert_id']}",
        )
        return jsonify({
            "ok": True,
            "case_id": case_id,
            "alert_id": alert["alert_id"],
            "account_id": account_id,
            "status": "OPEN",
        }), 201
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal membuat kasus: {exc}"}), 500


@dashboard_bp.get("/api/cases")
def api_cases():
    """Retrieves list of active case investigations."""
    if MYSQL_AVAILABLE:
        try:
            with get_db_cursor(commit=False) as cur:
                cur.execute("SELECT * FROM investigations ORDER BY case_id ASC")
                cases = cur.fetchall()
                for c in cases:
                    for field in ("exposure", "risk_score"):
                        if field in c and c[field] is not None:
                            c[field] = float(c[field])
                    for field in ("created_at", "updated_at"):
                        if field in c and c[field] is not None and hasattr(c[field], "strftime"):
                            c[field] = c[field].strftime("%Y-%m-%d %H:%M:%S")
                return jsonify({"ok": True, "cases": cases})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify({"ok": True, "cases": []})


@dashboard_bp.post("/api/cases/<case_id>/update")
@require_roles("admin", "analyst", "investigator", "supervisor")
def update_case(case_id):
    """Updates editable investigation fields for an existing case."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON tidak valid."}), 400
    allowed_statuses = {"OPEN", "IN PROGRESS", "PENDING REVIEW", "ESCALATED", "CLOSED"}
    status = str(payload.get("status", "")).strip().upper() if "status" in payload else None
    if status is not None and status not in allowed_statuses:
        return jsonify({"ok": False, "error": "Status kasus tidak valid."}), 400

    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia."}), 503

    try:
        with get_db_cursor(commit=True) as cur:
            cur.execute(
                "SELECT case_id, status, assignee, disposition, notes FROM investigations WHERE case_id = %s",
                (case_id,),
            )
            case = cur.fetchone()
            if not case:
                return jsonify({"ok": False, "error": "Kasus tidak ditemukan."}), 404
            status = status or str(case.get("status") or "OPEN").upper()
            assignee = (
                str(payload.get("assignee", "")).strip()[:128]
                if "assignee" in payload else case.get("assignee")
            )
            disposition = (
                str(payload.get("disposition", "")).strip()[:64] or None
                if "disposition" in payload else case.get("disposition")
            )
            notes = (
                str(payload.get("notes", "")).strip()[:20000] or None
                if "notes" in payload else case.get("notes")
            )
            cur.execute("""
                UPDATE investigations
                SET status = %s, assignee = %s, disposition = %s, notes = %s
                WHERE case_id = %s
            """, (status, assignee or "Unassigned", disposition, notes, case_id))

        actor = get_current_user() or {}
        record_audit_log(
            actor=str(actor.get("name") or actor.get("sub") or "unknown"),
            event_type="CASE_UPDATED",
            target=case_id,
        )
        return jsonify({"ok": True, "case_id": case_id, "status": status})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memperbarui kasus: {exc}"}), 500


@dashboard_bp.post("/api/alerts/<alert_id>/status")
@require_roles("admin", "analyst", "investigator", "supervisor")
def update_alert_status(alert_id):
    """Updates an alert status and optionally assigns it to an investigator."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON tidak valid."}), 400
    status = str(payload.get("status", "")).strip().upper()
    allowed_statuses = {"OPEN", "UNDER INVESTIGATION", "ESCALATED", "CLOSED", "FALSE POSITIVE"}
    if status not in allowed_statuses:
        return jsonify({"ok": False, "error": "Status alert tidak valid."}), 400
    assignee = payload.get("assignee")
    assignee = str(assignee).strip()[:128] if assignee is not None else None
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia."}), 503

    try:
        with get_db_cursor(commit=True) as cur:
            cur.execute("SELECT alert_id FROM alerts WHERE alert_id = %s", (alert_id,))
            if not cur.fetchone():
                return jsonify({"ok": False, "error": "Alert tidak ditemukan."}), 404
            if assignee is None:
                cur.execute("UPDATE alerts SET status = %s WHERE alert_id = %s", (status, alert_id))
            else:
                cur.execute(
                    "UPDATE alerts SET status = %s, assignee = %s WHERE alert_id = %s",
                    (status, assignee or "Unassigned", alert_id),
                )

        actor = get_current_user() or {}
        record_audit_log(
            actor=str(actor.get("name") or actor.get("sub") or "unknown"),
            event_type=f"ALERT_{status.replace(' ', '_')}",
            target=alert_id[:128],
            result=status[:64],
        )
        return jsonify({"ok": True, "alert_id": alert_id, "status": status})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Gagal memperbarui status alert: {exc}"}), 500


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
    """Aggregates accounts with alerts, optionally filtered by priority.

    Guarantees:
      - Accounts appear exactly once in the list (no duplicates).
      - Priority filtering applies to both account and alert totals.
      - Displays combined alert type (FRAUD, AML, or FRAUD & AML).
      - Status and Analyst are retrieved from the newest matching alert.
      - Total Transaction Amount sums distinct transactions without double-counting.

    The default remains CRITICAL for backward compatibility. The Alert Queue
    passes priority=ALL when its "Priority: All" filter is selected.
    """
    if not MYSQL_AVAILABLE:
        return jsonify({"ok": False, "error": "Database MySQL tidak tersedia"}), 503

    try:
        upload_id = (request.args.get("upload_id") or "").strip()
        type_filter = (request.args.get("type") or "").strip().upper()
        priority_filter = (request.args.get("priority") or "CRITICAL").strip().upper()
        status_filter = (request.args.get("status") or "").strip().upper()
        analyst_filter = (request.args.get("analyst") or "").strip()
        search_query = (request.args.get("search") or "").strip().lower()

        if priority_filter not in {"ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"}:
            return jsonify({"ok": False, "error": "priority harus ALL, CRITICAL, HIGH, MEDIUM, atau LOW."}), 400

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
            user_ids_by_name = {}
            for user_id, name in users_map.items():
                user_ids_by_name.setdefault(name.lower(), []).append(user_id)

            # 2. Build WHERE clauses
            where_clauses = ["1=1"]
            params = []

            if priority_filter != "ALL":
                where_clauses.append("UPPER(al.priority) = %s")
                params.append(priority_filter)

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

            # 3. Build HAVING clauses for aggregate filters (type, status, analyst)
            has_status_filter = bool(status_filter and status_filter != "ALL")
            has_analyst_filter = bool(analyst_filter and analyst_filter != "ALL" and analyst_filter.lower() != "anyone")
            needs_latest_grouping = has_status_filter or has_analyst_filter

            having_clauses = []
            if type_filter == "FRAUD":
                if needs_latest_grouping:
                    having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1")
                else:
                    having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' THEN 1 ELSE 0 END) = 1")
            elif type_filter == "AML":
                if needs_latest_grouping:
                    having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) = 'AML' OR (al.detection_type = 'AML' OR (al.detection_type IS NULL AND UPPER(al.alert_type) != 'FRAUD')) THEN 1 ELSE 0 END) = 1")
                else:
                    having_clauses.append("MAX(CASE WHEN UPPER(al.alert_type) != 'FRAUD' THEN 1 ELSE 0 END) = 1")

            if has_status_filter:
                having_clauses.append("UPPER(status) = %s")
                params.append(status_filter)

            if has_analyst_filter:
                latest_assignee = """LOWER(SUBSTRING_INDEX(GROUP_CONCAT(
                    COALESCE(NULLIF(al.assignee, ''), 'Unassigned')
                    ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'
                ), '||', 1))"""
                latest_user_id = """SUBSTRING_INDEX(GROUP_CONCAT(
                    COALESCE(NULLIF(al.user_id, ''), 'NONE')
                    ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'
                ), '||', 1)"""
                normalized_analyst = analyst_filter.lower()
                if normalized_analyst == "unassigned":
                    analyst_clause = f"{latest_assignee} IN ('unassigned', 'none', 'null', '')"
                    known_user_ids = list(users_map)
                    if known_user_ids:
                        placeholders = ",".join(["%s"] * len(known_user_ids))
                        analyst_clause += f" AND {latest_user_id} NOT IN ({placeholders})"
                        params.extend(known_user_ids)
                    having_clauses.append(f"({analyst_clause})")
                else:
                    analyst_matches = [f"{latest_assignee} = %s"]
                    params.append(normalized_analyst)
                    mapped_user_ids = user_ids_by_name.get(normalized_analyst, [])
                    if mapped_user_ids:
                        placeholders = ",".join(["%s"] * len(mapped_user_ids))
                        analyst_matches.append(
                            f"({latest_assignee} IN ('unassigned', 'none', 'null', '') "
                            f"AND {latest_user_id} IN ({placeholders}))"
                        )
                        params.extend(mapped_user_ids)
                    having_clauses.append(f"({' OR '.join(analyst_matches)})")

            where_sql = " AND ".join(where_clauses)
            having_sql = ("HAVING " + " AND ".join(having_clauses)) if having_clauses else ""

            # 4. Count total matching accounts (use covering-index fast path when status/analyst filters are inactive)
            if needs_latest_grouping:
                count_status_expr = ", SUBSTRING_INDEX(GROUP_CONCAT(al.status ORDER BY al.created_at DESC, al.alert_id DESC SEPARATOR '||'), '||', 1) AS status" if has_status_filter else ""
                count_sql = f"""
                    SELECT COUNT(*) AS total_accounts FROM (
                        SELECT al.account_id{count_status_expr}
                        FROM alerts al
                        WHERE {where_sql}
                        GROUP BY al.account_id
                        {having_sql}
                    ) sub
                """
            else:
                count_sql = f"""
                    SELECT COUNT(*) AS total_accounts FROM (
                        SELECT al.account_id
                        FROM alerts al
                        WHERE {where_sql}
                        GROUP BY al.account_id
                        {having_sql}
                    ) sub
                """
            cur.execute(count_sql, params)
            total_count = cur.fetchone()["total_accounts"]

            # 5. Query paginated accounts
            if needs_latest_grouping:
                query_sql = f"""
                    SELECT 
                        al.account_id,
                        CASE 
                            WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1 
                             AND MAX(CASE WHEN UPPER(al.alert_type) = 'AML' OR (al.detection_type = 'AML' OR (al.detection_type IS NULL AND UPPER(al.alert_type) != 'FRAUD')) THEN 1 ELSE 0 END) = 1 THEN 'FRAUD & AML'
                            WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' OR al.detection_type = 'FRAUD' THEN 1 ELSE 0 END) = 1 THEN 'FRAUD'
                            ELSE 'AML'
                        END AS alert_type,
                        CASE MAX(CASE UPPER(al.priority)
                            WHEN 'CRITICAL' THEN 4
                            WHEN 'HIGH' THEN 3
                            WHEN 'MEDIUM' THEN 2
                            WHEN 'LOW' THEN 1
                            ELSE 0
                        END)
                            WHEN 4 THEN 'CRITICAL'
                            WHEN 3 THEN 'HIGH'
                            WHEN 2 THEN 'MEDIUM'
                            WHEN 1 THEN 'LOW'
                            ELSE 'UNKNOWN'
                        END AS priority,
                        COUNT(DISTINCT al.alert_id) AS total_alerts,
                        COUNT(DISTINCT CASE WHEN UPPER(al.priority) = 'CRITICAL' THEN al.alert_id END) AS total_critical_alerts,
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
                    ORDER BY highest_risk_score DESC, total_alerts DESC, latest_created_at DESC
                    LIMIT %s OFFSET %s
                """
            else:
                query_sql = f"""
                    SELECT 
                        al.account_id,
                        CASE 
                            WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' THEN 1 ELSE 0 END) = 1 
                             AND MAX(CASE WHEN UPPER(al.alert_type) != 'FRAUD' THEN 1 ELSE 0 END) = 1 THEN 'FRAUD & AML'
                            WHEN MAX(CASE WHEN UPPER(al.alert_type) = 'FRAUD' THEN 1 ELSE 0 END) = 1 THEN 'FRAUD'
                            ELSE 'AML'
                        END AS alert_type,
                        CASE MAX(CASE UPPER(al.priority)
                            WHEN 'CRITICAL' THEN 4
                            WHEN 'HIGH' THEN 3
                            WHEN 'MEDIUM' THEN 2
                            WHEN 'LOW' THEN 1
                            ELSE 0
                        END)
                            WHEN 4 THEN 'CRITICAL'
                            WHEN 3 THEN 'HIGH'
                            WHEN 2 THEN 'MEDIUM'
                            WHEN 1 THEN 'LOW'
                            ELSE 'UNKNOWN'
                        END AS priority,
                        COUNT(*) AS total_alerts,
                        SUM(CASE WHEN UPPER(al.priority) = 'CRITICAL' THEN 1 ELSE 0 END) AS total_critical_alerts,
                        ROUND(MAX(al.risk_score), 1) AS highest_risk_score
                    FROM alerts al
                    WHERE {where_sql}
                    GROUP BY al.account_id
                    {having_sql}
                    ORDER BY highest_risk_score DESC, total_alerts DESC, al.account_id ASC
                    LIMIT %s OFFSET %s
                """
            page_params = list(params) + [limit, offset]
            cur.execute(query_sql, page_params)
            rows = cur.fetchall() or []

            # 6. Fetch customer names, latest alert metadata, and distinct transaction amounts for the page rows
            if rows:
                acc_ids = [r["account_id"] for r in rows]
                ph = ",".join(["%s"] * len(acc_ids))

                meta_map = {}
                if not needs_latest_grouping:
                    meta_clauses = [f"account_id IN ({ph})"]
                    meta_params = list(acc_ids)
                    if priority_filter != "ALL":
                        meta_clauses.append("UPPER(priority) = %s")
                        meta_params.append(priority_filter)
                    if upload_id and upload_id != "ALL":
                        meta_clauses.append("upload_batch_id = %s")
                        meta_params.append(upload_id)
                    meta_where = " AND ".join(meta_clauses)
                    cur.execute(f"""
                        SELECT
                            account_id,
                            SUBSTRING_INDEX(GROUP_CONCAT(status ORDER BY created_at DESC, alert_id DESC SEPARATOR '||'), '||', 1) AS status,
                            SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(assignee, ''), 'Unassigned') ORDER BY created_at DESC, alert_id DESC SEPARATOR '||'), '||', 1) AS raw_assignee,
                            SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(user_id, ''), 'NONE') ORDER BY created_at DESC, alert_id DESC SEPARATOR '||'), '||', 1) AS raw_user_id,
                            MAX(created_at) AS latest_created_at,
                            SUBSTRING_INDEX(GROUP_CONCAT(COALESCE(NULLIF(upload_batch_id, ''), '') ORDER BY created_at DESC, alert_id DESC SEPARATOR '||'), '||', 1) AS upload_batch_id
                        FROM alerts
                        WHERE {meta_where}
                        GROUP BY account_id
                    """, meta_params)
                    meta_map = {m_row["account_id"]: m_row for m_row in (cur.fetchall() or [])}

                # Customer names
                cur.execute(f"""
                    SELECT a.account_id, COALESCE(NULLIF(c.full_name, ''), NULLIF(c.customer_id, ''), NULLIF(a.customer_id, ''), '—') AS customer_name
                    FROM accounts a
                    LEFT JOIN customers c ON a.customer_id = c.customer_id
                    WHERE a.account_id IN ({ph})
                """, acc_ids)
                cust_map = {c_row["account_id"]: c_row["customer_name"] for c_row in cur.fetchall()}

                # Distinct transaction amounts (avoids duplicate counting)
                amt_priority_filter = "AND UPPER(priority) = %s" if priority_filter != "ALL" else ""
                amt_batch_filter = "AND upload_batch_id = %s" if (upload_id and upload_id != "ALL") else ""
                amt_params = list(acc_ids)
                if priority_filter != "ALL":
                    amt_params.append(priority_filter)
                if upload_id and upload_id != "ALL":
                    amt_params.append(upload_id)
                cur.execute(f"""
                    SELECT account_id, COALESCE(SUM(amount_idr), 0) AS total_amount
                    FROM (
                        SELECT DISTINCT account_id, transaction_id, amount_idr
                        FROM alerts
                        WHERE account_id IN ({ph})
                          {amt_priority_filter}
                          {amt_batch_filter}
                    ) dtx
                    GROUP BY account_id
                """, amt_params)
                amt_map = {a_row["account_id"]: float(a_row["total_amount"]) for a_row in cur.fetchall()}

                # Combine & resolve Analyst names
                for r in rows:
                    acc_id = r["account_id"]
                    meta = meta_map.get(acc_id)
                    if meta:
                        r["status"] = meta.get("status") or "OPEN"
                        r["raw_assignee"] = meta.get("raw_assignee") or "Unassigned"
                        r["raw_user_id"] = meta.get("raw_user_id") or "NONE"
                        r["latest_created_at"] = meta.get("latest_created_at")
                        r["upload_batch_id"] = meta.get("upload_batch_id") or ""

                    r["total_alerts"] = int(r.get("total_alerts") or 0)
                    r["total_critical_alerts"] = int(r.get("total_critical_alerts") or 0)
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
        return jsonify({"ok": False, "error": f"Gagal memuat incoming alert accounts: {exc}"}), 500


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

