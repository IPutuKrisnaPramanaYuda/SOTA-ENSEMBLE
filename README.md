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

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost kagglehub
