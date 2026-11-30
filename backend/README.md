# Backend FCIP (Financial Crime Intelligence Platform)

Layanan backend Flask berbasis modular yang menyediakan antarmuka REST API untuk autentikasi pengguna (JWT), otorisasi berbasis peran (RBAC), deteksi kejahatan finansial secara real-time, dan integrasi dataset.

---

## 🏗️ Struktur Arsitektur Backend

- **`app.py`**: Entry point aplikasi Flask. Mendaftarkan blueprint modular, mengonfigurasi header CORS, dan batas ukuran upload payload (50 MB).
- **`login.py`**: Suite pengujian backend mandiri yang mencakup 9 skenario pengujian komprehensif.
- **`routes/`**:
  - `auth_routes.py`: Endpoint login, sesi profil, registrasi, persetujuan admin, dan audit trail log.
  - `dashboard_routes.py`: Endpoint rendering dashboard utama (`/`), ringkasan statistik, stream alerts, investigasi cases, dan metrik model.
  - `dataset_routes.py`: Endpoint staging dataset, pemrosesan upload batch, dan generator data dummy.
  - `predict_routes.py`: Endpoint inferensi prediksi transaksi tunggal real-time.
- **`services/`**:
  - `auth_service.py`: Pembuatan dan verifikasi token JWT HMAC-SHA256, decorator `@require_roles`, serta pencatatan log audit.
  - `ml_service.py`: Caching model Random Forest, pembacaan skor transaksi cepat, dan scoring inferensi.
  - `dataset_service.py`: Penggabungan data referensi nasabah/merchant/perangkat, perhitungan fitur transaksi baru, dan scoring batch.
- **`aml/`**: Skema fitur transaksi AML (46 fitur) dan fungsi pra-pemrosesan `prepare_aml_features`.
- **`fraud/`**: Heuristik pendeteksian anomali transaksi (CTR >= 500 juta, perangkat emulator/rooted, structuring pattern).
- **`models/`**: Penyimpanan artefak model machine learning terlatih (`.joblib`) dan metrik held-out evaluation (`.json`).
- **`config/`**:
  - `paths.py`: Resolusi path dinamis relatif terhadap root project menggunakan `pathlib.Path`.
  - `settings.py`: Pemuatan konfigurasi database dan rahasia enkripsi dari file `.env`.
- **`utils/`**:
  - `db.py`: Utilitas koneksi database MariaDB / MySQL dengan connection context manager.

---

## 🧪 Eksekusi Pengujian

Untuk memverifikasi fungsionalitas seluruh modul backend:
```bash
python -X utf8 backend/login.py
```
Semua 9 test suite harus lolos dengan hasil status `0`.
