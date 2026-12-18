"""Model configuration, retraining, and join provenance APIs."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.services.auth_service import require_roles
from backend.services.model_management import (
    build_feedback_training_frame,
    get_join_provenance,
    load_model_config,
    retrain_from_feedback,
    save_model_config,
    validate_model_config,
)

model_bp = Blueprint("model_bp", __name__)
EDITOR_ROLES = ("admin", "supervisor")
READER_ROLES = (*EDITOR_ROLES, "analyst", "auditor")


@model_bp.get("/api/model-management/config")
@require_roles(*READER_ROLES)
def get_model_management_config():
    model_type = str(request.args.get("model_type") or "aml").lower()
    try:
        config, source = load_model_config(model_type)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "config": config, "source": source})


@model_bp.post("/api/model-management/config")
@require_roles(*EDITOR_ROLES)
def update_model_management_config():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Body harus objek JSON"}), 400
    try:
        config = validate_model_config(
            payload.get("model_type"),
            payload.get("algorithm"),
            payload.get("parameters"),
            payload.get("artifact_suffix"),
        )
        saved = save_model_config(config)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": "Konfigurasi gagal disimpan", "details": str(exc)}), 500
    return jsonify({"ok": True, "config": saved})


@model_bp.post("/api/model-management/retrain")
@require_roles(*EDITOR_ROLES)
def retrain_model_management():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Body harus objek JSON"}), 400
    try:
        result = retrain_from_feedback(
            payload.get("model_type"),
            payload.get("algorithm"),
            payload.get("parameters") or {},
            payload.get("artifact_suffix"),
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": "Retraining gagal", "details": str(exc)}), 500
    return jsonify(result), 201


@model_bp.get("/api/model-management/feedback-summary")
@require_roles(*READER_ROLES)
def model_feedback_summary():
    model_type = str(request.args.get("model_type") or "aml").lower()
    try:
        _, summary = build_feedback_training_frame(model_type)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": "Feedback tidak dapat dibaca", "details": str(exc)}), 500
    return jsonify({"ok": True, "summary": summary})


@model_bp.get("/api/model-management/join-provenance")
@require_roles(*READER_ROLES)
def model_join_provenance():
    dataset_name = request.args.get("dataset_name") or None
    try:
        max_rows = int(request.args.get("max_rows", "100000"))
    except ValueError:
        return jsonify({"ok": False, "error": "max_rows harus angka"}), 400
    if max_rows < 1 or max_rows > 100000:
        return jsonify({"ok": False, "error": "max_rows harus 1-100000"}), 400
    try:
        provenance = get_join_provenance(dataset_name, max_rows)
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": "Join provenance gagal", "details": str(exc)}), 500
    return jsonify({"ok": True, "provenance": provenance})
