# Financial Crime Intelligence Platform (FCIP) - Indonesia

Platform intelijen kejahatan keuangan (AML & Fraud Monitoring) end-to-end yang memadukan machine learning Random Forest, deteksi anomali real-time, manajemen investigasi kasus (Case Management), role-based access control (RBAC), dan visualisasi data interaktif untuk sektor finansial di Indonesia.

---

## 📁 Struktur Folder Proyek

```text
FCIP/
├── backend/                  # Layanan backend Flask modular & REST API
│   ├── app.py                # Entry point aplikasi backend Flask
│   ├── login.py              # Suite pengujian autentikasi & RBAC
│   ├── routes/               # Modular route blueprints (auth, dashboard, datasets, predict)
│   ├── services/             # Business logic (auth, ML scoring, staging dataset)
│   ├── fraud/                # Heuristik deteksi fraud & skor anomali
│   ├── aml/                  # Feature schema & Random Forest pipeline AML
│   ├── models/               # Model ML tersimpan (.joblib) & metrik evaluasi
│   ├── utils/                # Database connector & utilitas MariaDB
│   ├── config/               # Path resolution & environment settings
│   ├── requirements.txt      # Dependensi khusus backend
│   └── README.md
│
├── frontend/                 # Tampilan dashboard antarmuka pengguna
│   ├── dashboard/            # Template utama dashboard FCIP (dashboard-fcip.html)
│   ├── css/                  # Styling & tema antarmuka
│   ├── js/                   # Komponen JavaScript modular
│   ├── assets/               # Aset gambar, ikon, dan branding FCIP
│   └── README.md
│
├── database/                 # Skema basis data, dataset, migrasi, dan seeders
│   ├── dataset/              # Dataset terpartisi per kategori:
│   │   ├── fraud/            # Dataset transaksi anomali & fraud
│   │   ├── aml/              # Dataset transaksi AML & sampling
│   │   ├── customer/         # Data profil nasabah & merchant sintetis
│   │   ├── device/           # Data fingerprint perangkat nasabah
│   │   ├── account/          # Data akun e-wallet & rekening
│   │   └── transaction/      # Data 350.000 transaksi dan staging uploads
│   ├── migrations/           # Skema DDL MariaDB (001_initial_schema.sql)
│   ├── seeds/                # Skrip seeding data otomatis ke database
│   └── README.md
│
├── docs/                     # Dokumentasi arsitektur dan teknis
│   ├── architecture/         # Diagram dan spesifikasi arsitektur sistem
│   └── documentation/        # Laporan evaluasi model ML & sampling
│
├── scripts/                  # Skrip operasional, runner, dan training
│   ├── run_server.py         # Skrip peluncur server backend (port 5001)
│   └── train_model.py        # Skrip pelatihan ulang model Random Forest
│
├── tests/                    # Unit & integration testing suites
│   └── test_login.py         # Runner pengujian otomatis 9 test suites
│
├── .env.example              # Contoh variabel konfigurasi lingkungan
├── .gitignore                # Aturan pengabaian file Git
├── README.md                 # Dokumentasi utama proyek
└── requirements.txt          # Dependensi Python level root
```

---

## 🚀 Panduan Memulai Cepat

### 1. Prasyarat Sistem
- Python 3.10+ (dengan virtual environment aktif)
- MariaDB / MySQL 10.4+ pada port `3306` (database `financial_crime`)

### 2. Konfigurasi Lingkungan & Database
1. Buat database MariaDB/MySQL:
```sql
CREATE DATABASE IF NOT EXISTS financial_crime;
```
2. Impor struktur skema database:
```bash
mysql -u root -p financial_crime < database/schema.sql
```
3. Salin file `.env.example` menjadi `.env`:
```bash
cp .env.example .env
```
Sesuaikan kredensial database lokal di `.env`:
```ini
DB_HOST=localhost
DB_PORT=3306
DB_NAME=financial_crime
DB_USER=root
DB_PASSWORD=
SECRET_KEY=fcip-secret-token-key-2026-indonesia
AUTH_MODE=local_jwt
```

### 3. Menjalankan Server Backend
Jalankan server menggunakan skrip runner:
```bash
python scripts/run_server.py
```
Aplikasi akan aktif di **http://127.0.0.1:5001/**.

### 4. Upload dan Menjalankan Deteksi AML & Fraud
1. Masuk ke **Data Operations → Unified Data Upload** dengan akun ber-role `admin`, `analyst`, atau `data_engineer`.
2. Unggah file transaksi CSV/Excel yang memiliki `transaction_id`, `account_id`, kolom nominal (`amount_idr`, `amount`, atau `amount_original`), serta kolom waktu transaksi (`value_datetime_utc` atau `transaction_time`). Maksimal lima file per batch; total request dibatasi 50 MB.
3. File Customer, Account, Device, dan Merchant dapat disertakan untuk memperkaya fitur Fraud, tetapi tidak wajib jika referensinya sudah tersedia di database.
4. Periksa hasil deteksi dan validasi kolom, beri nama batch, lalu jalankan pipeline. Batch yang berhasil diproses tercatat pada riwayat upload, dashboard alert, dan laporan.

Status model dapat diperiksa melalui `http://127.0.0.1:5001/api/health`; endpoint `http://127.0.0.1:5001/api/fraud-metrics` menampilkan metrik evaluasi Fraud. Model berstatus siap hanya berarti model dapat dimuat—bukan jaminan kualitas deteksi. Evaluasi metrik pada data yang sesuai sebelum menggunakan hasil untuk keputusan operasional.

### Membuat Kasus Investigasi dari Alert
1. Buka **Alert Queue**, lalu klik **Account ID** untuk membuka detail akun.
2. Klik **Buat Kasus**. Sistem menautkan kasus baru ke alert berisiko tertinggi pada akun dan batch yang sedang dipilih.
3. Buka **Case Management** untuk memperbarui status, penyelidik, disposisi, dan catatan. Alert yang sudah memiliki kasus tidak dapat dibuatkan duplikat.

### Menggunakan Reporting
1. Buka **Reporting**, pilih jenis laporan (Comprehensive, Fraud, AML, atau Cases), tingkat risiko, dan rentang waktu.
2. Klik **Apply Scope** untuk memperbarui metrik. Rentang 7/30 hari memakai waktu pencatatan data; **Current Active Batch** memakai batch upload terbaru.
3. Klik **Export CSV Report** untuk mengunduh data dengan cakupan filter yang sama. Jenis **Cases** mengekspor catatan investigasi.
4. SLA ditampilkan sebagai **N/A** karena skema saat ini tidak menyimpan tenggat dan waktu penyelesaian yang dapat diverifikasi. Disposisi STR/SAR bukan konfirmasi bahwa laporan telah disampaikan ke regulator.

### 5. Menjalankan Suite Pengujian Otomatis
Jalankan verifikasi sistem untuk autentikasi RBAC dan incoming critical accounts triage:
```bash
# 1. Pengujian 9 Test Suite Autentikasi, RBAC & Model Scoring
python tests/test_login.py

# 2. Pengujian 11 Test Suite Triage Akun Critical (Fraud & AML)
python tests/test_critical_accounts_e2e.py
```

---

## 👥 Pengguna Default & Role Autentikasi

Semua akun default menggunakan kata sandi: `Password123!`

| Role | Email Institusi | Hak Akses Utama |
|---|---|---|
| **Admin** | `admin@fcip.id` | Persetujuan akun pengguna, manajemen user, pemantauan penuh sistem |
| **Analyst** | `analyst@fcip.id` | Scoring transaksi baru, upload batch dataset, analisis alert |
| **Investigator** | `investigator@fcip.id` | Investigasi kasus kejahatan, pembuatan laporan PPTAT/CTR/STR |
| **Supervisor** | `supervisor@fcip.id` | Review approval alert, penugasan kasus, eskalasi risiko |
| **Auditor** | `auditor@fcip.id` | Pemeriksaan log audit sistem, kepatuhan regulasi finansial |
