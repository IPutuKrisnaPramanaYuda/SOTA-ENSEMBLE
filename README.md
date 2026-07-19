# 🏆 SOTA Ensemble Model - Kaggle Playground Series S6E7

Repositori ini berisi skrip solusi *machine learning* untuk kompetisi **Kaggle Playground Series S6E7: Predicting Student Health Risk**. Skrip ini menggunakan pendekatan *State-of-the-Art* (SOTA) Ensemble yang menggabungkan tiga algoritma *Gradient Boosting* terkuat saat ini untuk memaksimalkan skor **Balanced Accuracy**.

## 🚀 Ikhtisar Proyek

Tugas utama dalam kompetisi ini adalah mengklasifikasikan kondisi kesehatan siswa ke dalam tiga kategori: `at-risk`, `unhealthy`, atau `fit` berdasarkan data tabular. 

Karena kompetisi ini dievaluasi menggunakan metrik **Balanced Accuracy**, skrip ini dirancang khusus untuk menangani *imbalanced data* dengan menerapkan pembobotan kelas secara otomatis (*class weights*) pada algoritma **LightGBM**, **XGBoost**, dan **CatBoost**.

## ✨ Fitur Utama

*   **Unduh Dataset Otomatis:** Terintegrasi dengan `kagglehub` untuk menarik data kompetisi terbaru secara langsung tanpa perlu pengunduhan manual.
*   **The "Holy Trinity" Ensemble:** Menggabungkan kekuatan prediksi *out-of-fold* menggunakan teknik *Soft Voting* (rata-rata probabilitas) dari:
    *   `LightGBM` (Cepat dan sangat efisien pada memori).
    *   `XGBoost` (Tangguh dengan metode pohon *histogram*).
    *   `CatBoost` (Performa superior dalam menangani data kategorikal).
*   **Stratified K-Fold Cross-Validation (5 Folds):** Memastikan distribusi target yang seimbang di setiap lipatan validasi dan mencegah kebocoran data (*data leakage*).
*   **Otomatisasi Kategori & Penanganan *Missing Values*:** Secara otomatis mendeteksi kolom berjenis *string/object*, menangani nilai `NaN` dengan memberikan label `"Missing"`, dan mengonversinya ke tipe `category` untuk pemrosesan *native* di dalam model *boosting*.

## 🛠️ Persyaratan Sistem (*Requirements*)

Pastikan *environment* Python Anda memiliki pustaka berikut. Skrip ini sangat disarankan untuk dijalankan di lingkungan *cloud* dengan dukungan GPU/CPU tinggi seperti **Kaggle Notebooks** atau **Google Colab**.


💻 Cara Penggunaan
Salin atau simpan seluruh skrip Python ke dalam satu sel di Jupyter Notebook atau sebagai file main.py.

Jalankan skrip. Skrip akan secara berurutan melakukan:

Pengunduhan train.csv, test.csv, dan sample_submission.csv via cache Kaggle.

Preprocessing variabel kategori dan target.

Melatih 3 model di masing-masing 5 lipatan data (total 15 sesi training).

Menampilkan Skor Akhir Lokal (Balanced Accuracy) sebagai tolak ukur performa.

Setelah proses selesai, skrip akan menghasilkan file submission_sota_ensemble.csv di direktori yang sama.

📈 Metrik Evaluasi
Kode ini dioptimalkan murni untuk Balanced Accuracy. Setiap algoritma di dalam skrip telah disuntikkan parameter penyeimbang bobot:

class_weight='balanced' pada LightGBM.

sample_weight=compute_sample_weight(...) pada XGBoost.

auto_class_weights='Balanced' pada CatBoost.

📁 Struktur Output
submission_sota_ensemble.csv: File hasil akhir yang siap diunggah (submit) ke Kaggle Leaderboard. File ini berisi dua kolom utama: id dan health_condition.

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost kagglehub
