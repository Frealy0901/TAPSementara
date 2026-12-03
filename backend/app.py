"""FCIP (Financial Crime Intelligence Platform) Modular Backend Application.

Main Flask entry point integrating authentication, dashboard operations,
dataset integration, and machine learning scoring services.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify

from backend.routes.auth_routes import auth_bp
from backend.routes.dashboard_routes import dashboard_bp
from backend.routes.dataset_routes import dataset_bp
from backend.routes.predict_routes import predict_bp

FRONTEND_DIR = PROJECT_ROOT / "Frontend" if (PROJECT_ROOT / "Frontend").exists() else PROJECT_ROOT / "frontend"

app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR / "pages"),
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static"
)
app.config["JSON_SORT_KEYS"] = False
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max payload


@app.errorhandler(413)
def upload_too_large(_error):
    """Handles payload too large errors for uploaded batches."""
    return jsonify({"ok": False, "error": "Ukuran file melebihi batas 50 MB."}), 413


@app.after_request
def add_security_and_cors_headers(response):
    """Sets standard cross-origin and security response headers."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    return response


# Register modular routes
app.register_blueprint(auth_bp)
app.register_blueprint(dashboard_bp)
app.register_blueprint(dataset_bp)
app.register_blueprint(predict_bp)

if __name__ == "__main__":
    ml_service_dir = PROJECT_ROOT / "ml-service"
    if (ml_service_dir / "app_fcip_data_operations_integrated.py").exists():
        if str(ml_service_dir) not in sys.path:
            sys.path.insert(0, str(ml_service_dir))
        from app_fcip_data_operations_integrated import app as integrated_app
        print("Starting FCIP Integrated Backend on http://127.0.0.1:5001 ...")
        integrated_app.run(host="127.0.0.1", port=5001, debug=False)
    else:
        print("Starting FCIP Modular Backend on http://127.0.0.1:5001 ...")
        app.run(host="127.0.0.1", port=5001, debug=False)
