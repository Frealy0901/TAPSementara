# Arsitektur Sistem FCIP

Dokumen ini adalah ringkasan arsitektur implementasi pada repository
CP_GroupA. Status deployment live perlu diverifikasi pada lingkungan yang digunakan.

## Komponen Tingkat Tinggi

```text
Browser
  |
  | HTTP/REST
  v
Frontend Jinja2/HTML/CSS/JavaScript
  |
  | API
  v
Flask application (backend/app.py)
  |-- routes/auth
  |-- routes/dashboard
  |-- routes/dataset
  |-- routes/predict
  `-- routes/rules
  |
  |-- services/auth
  |-- services/ML
  |-- services/dataset
  `-- services/demo & monitoring
  |
  +--> Supabase/PostgreSQL
  +--> artefak model lokal
  `--> staging/runtime temporary
```

## Persistence

Implementasi operasional saat ini menggunakan **Supabase PostgreSQL** melalui
utilitas koneksi PostgreSQL/psycopg. Komponen kompatibilitas atau skrip legacy
MariaDB/MySQL tidak menjadi arsitektur database utama sistem.

Skema target bootstrap berada pada `database/schema_supabase.sql`. Perubahan
MVP/fitur tambahan berada pada `database/migrations/`.

## Alur Inference

1. Transaksi diterima dari endpoint tunggal atau upload batch.
2. Fitur waktu, nominal, relasional, dan riwayat diturunkan atau digabungkan.
3. Pipeline preprocessing mengisi nilai numerik/kategorikal yang hilang.
4. Model AML/Fraud menghasilkan skor probabilitas.
5. Threshold/aturan menentukan prediksi dan alert sesuai jalur implementasi.
6. Hasil dapat dipersistkan ke Supabase dan ditampilkan pada UI.

Model AML dan Fraud V3 yang tersimpan menggunakan supervised Random Forest.
Nama artefak Fraud lama dapat mengandung `isolation_forest`, tetapi bukan bukti
bahwa algoritma aktif adalah Isolation Forest.

## Alur Training Relasional

`training_data.py` membangun matriks fitur dari lima sumber:

```text
transactions -> accounts -> customers
transactions -> devices
transactions -> merchants
```

Tabel gabungan digunakan untuk menghasilkan fitur 46 kolom serta fitur riwayat.
Diagram dan dokumentasi mencantumkan key join:

- transactions.account_id -> accounts.account_id;
- accounts.customer_id -> customers.customer_id;
- transactions.device_id -> devices.device_id;
- transactions.merchant_id -> merchants.merchant_id.

## Otorisasi

Autentikasi menggunakan token gaya JWT yang ditandatangani HMAC-SHA256 pada
implementasi lokal dan dibatasi oleh decorator role. Konfigurasi dan deployment
Supabase Auth atau provider lain diperlakukan sebagai komponen yang terpisah.

## Batas Klaim

- Artefak V3 dievaluasi pada data sintetis.
- Hasil V3 tidak merupakan bukti performa transaksi nyata atau kesiapan produksi.
- Status upload, quarantine, rules, graph, dan screening dibedakan sebagai
  MVP/demo atau implementasi yang terverifikasi pada database live.
- Retraining berbasis case dinyatakan parsial sampai seluruh alur data,
  evaluasi, approval, dan activation terverifikasi.
