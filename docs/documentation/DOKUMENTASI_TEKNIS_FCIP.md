# DOKUMENTASI TEKNIS FCIP

**Financial Crime Intelligence Platform (FCIP)**  
**Arsitektur, implementasi, dan batas klaim**

## 1. Ringkasan

FCIP adalah aplikasi demonstrasi pemantauan AML dan Fraud berbasis Flask,
Scikit-Learn, dan Supabase/PostgreSQL. Implementasi mencakup:

- dashboard dan antrean alert;
- autentikasi lokal berbasis token JWT/HMAC-SHA256 dan RBAC;
- unggah, validasi, karantina, dan scoring dataset;
- model AML dan Fraud Random Forest;
- manajemen kasus;
- rule management, screening demo, party risk, dan monitoring MVP.

Rekaman/label model saat ini bersumber dari data sintetis. Sistem belum mengklaim
deteksi yang terverifikasi pada transaksi nyata atau keputusan operasional
produksi.

## 2. Basis Teknologi Aktual

| Lapisan | Teknologi |
|---|---|
| Backend | Python, Flask |
| ML | pandas, NumPy, scikit-learn, joblib |
| Basis data target | Supabase PostgreSQL |
| Driver Python | psycopg atau psycopg2 |
| Frontend | Jinja2, HTML/CSS/JavaScript |
| Deployment | Vercel dan konfigurasi serverless |

Komponen MariaDB/MySQL, `schema.sql`, dan skrip legacy diperlakukan sebagai
jejak migrasi atau kompatibilitas.
Arsitektur operasional yang didokumentasikan untuk sistem saat ini berfokus pada
Supabase/PostgreSQL.

## 3. Arsitektur

```text
Browser
  -> Flask routes
  -> services/pipeline ML
  -> Supabase PostgreSQL
  -> response JSON/template Jinja2
```

Komponen utama:

- `backend/app.py`: inisialisasi Flask dan registrasi blueprint.
- `backend/routes/`: endpoint autentikasi, dashboard, dataset, prediksi, dan rules.
- `backend/services/`: pemuatan ML, pengayaan fitur, staging, resolusi entitas,
  party risk, dan layanan demo.
- `backend/aml/` dan `backend/fraud/`: training dan definisi pipeline.
- `backend/models/`: artefak `.joblib` dan metrik `.json`.
- `database/schema_supabase.sql`: bootstrap skema PostgreSQL.
- `database/migrations/`: perubahan skema tambahan.

## 4. Alur Unggah dan Penilaian

1. User mengunggah satu atau beberapa file.
2. File dikenali berdasarkan kolom; format dan ukuran diperiksa.
3. Baris transaksi yang bermasalah dapat dipisahkan ke karantina.
4. Baris valid diubah menjadi fitur dan diberi skor.
5. Prediksi, alert, dan metadata batch dapat dipersistkan apabila skema dan
   koneksi database tersedia.
6. Hasil ditampilkan pada UI. Staging Vercel bersifat sementara dan bukan
   penyimpanan permanen.

## 5. Pipeline ML

### 5.1 Model aktif

AML dan Fraud versi v3 yang tersimpan saat ini menggunakan pipeline supervised
Random Forest. Fraud memiliki nama file artefak historis yang mengandung
`isolation_forest`, tetapi kode training Fraud v3 dan metriknya mencatat
RandomForestClassifier.

Nilai pada dokumentasi ini mengacu pada artefak V3 yang tersedia dalam implementasi:

| Model | Train | Validation | Test | Threshold V3 |
|---|---:|---:|---:|---:|
| AML | 70.000 | 15.000 | 15.000 | 0.674719 |
| Fraud | 70.000 | 15.000 | 15.000 | 0.694745 |

Hasil tersebut berasal dari pembagian kronologis pada dataset sintetis. Angka
bukan bukti performa pada transaksi nyata dan bukan sertifikasi produksi.

### 5.2 Fitur

Pipeline training menggunakan 46 fitur relasional (20 numerik dan 26 kategorikal).
Daftar kanonis dibaca dari `backend/aml/random_forest.py` dan
`backend/services/training_data.py`.

### 5.3 Pembentukan tabel model

Training relational data menggabungkan:

```text
transactions
  LEFT JOIN accounts pada account_id
accounts
  LEFT JOIN customers pada customer_id
transactions
  LEFT JOIN devices pada device_id
transactions
  LEFT JOIN merchants pada merchant_id
  -> tabel/ DataFrame enriched
  -> rekayasa fitur sejarah
  -> matriks 46 fitur
```

Tabel gabungan merupakan proses DataFrame training. Penyimpanan permanen tabel
gabungan tersebut belum menjadi bagian klaim dokumentasi; klaim data dan
deployment live mengikuti hasil implementasi serta verifikasi pada lingkungan
yang digunakan.