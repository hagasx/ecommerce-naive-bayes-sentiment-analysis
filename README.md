# 🇮🇩 Analisis Sentimen Ulasan E-Commerce (Indonesian Sentiment Analysis)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![Sastrawi](https://img.shields.io/badge/NLP-Sastrawi-green.svg)](https://github.com/sastrawi/sastrawi)

Aplikasi berbasis web ini dirancang untuk menganalisis sentimen (Positif, Negatif, Netral) dari ulasan produk e-commerce berbahasa Indonesia secara otomatis. Sistem ini dibangun menggunakan pendekatan *Machine Learning* klasik yang dioptimalkan untuk pemrosesan teks.

---

## 📖 Latar Belakang & Tujuan
Dalam dunia e-commerce yang kompetitif, ulasan pelanggan adalah aset "Voice of Customer" yang sangat berharga. Namun, membaca ribuan ulasan secara manual sangat tidak efisien. 
**Tujuan proyek ini adalah:**
1.  **Otomasi**: Mengklasifikasikan ribuan ulasan dalam hitungan detik.
2.  **Insight Bisnis**: Memahami persepsi pelanggan terhadap produk/layanan.
3.  **Handling Bahasa Informal**: Menangani tantangan teks Indonesia yang penuh singkatan dan bahasa gaul (*slang*).

---

## 🔬 Metodologi & Teori (Untuk Presentasi)

Sistem ini mengikuti alur kerja *Natural Language Processing* (NLP) standar:

### 1. Preprocessing (Prapemrosesan Data)
Tahap krusial untuk membersihkan data "kotor" agar siap diolah model.
- **Cleaning**: Menghapus angka, tanda baca, dan *case folding* (huruf kecil semua).
- **Slang Normalization (Penting)**: Mengubah kata tidak baku menjadi baku menggunakan kamus kustom.
  - *Contoh*: "gak" $\rightarrow$ "tidak", "bgs" $\rightarrow$ "bagus".
  - *Teori*: Mengurangi *vocabulary size* yang tidak perlu dan menyatukan makna kata yang sama.
- **Stopword Removal**: Menghapus kata umum yang tidak membawa sentimen (e.g., "yang", "di", "dan").
- **Stemming (Sastrawi)**: Mengubah kata berimbuhan menjadi kata dasar.
  - *Contoh*: "membeli", "dibeli", "pembelian" $\rightarrow$ **"beli"**.
  - *Library*: Menggunakan `Sastrawi`, library khusus stemmer Bahasa Indonesia (algoritma Nazief & Adriani).

### 2. Feature Extraction: TF-IDF
Komputer tidak mengerti teks, jadi kita ubah menjadi angka (vektor).
- **Metode**: *Term Frequency - Inverse Document Frequency* (TF-IDF).
- **Teori**: Memberikan bobot tinggi pada kata unik yang spesifik pada dokumen tertentu, dan bobot rendah pada kata yang muncul di mana-mana.
- **N-Grams (Unigram + Bigram)**: Sistem tidak hanya melihat kata perkata, tapi juga pasangan kata.
  - *Kenapa?* Untuk menangkap konteks negasi.
  - *Contoh*: "tidak bagus". Jika dipisah ("tidak", "bagus"), "bagus" bernilai positif. Tapi dengan Bigram, "tidak bagus" dikenali sebagai satu kesatuan bermakna negatif.

### 3. Algoritma: Multinomial Naive Bayes
Model klasifikasi probabilistik berdasarkan **Teorema Bayes**.
- **Rumus Dasar**: $P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$
- **Kenapa Naive Bayes?**
  1.  **Cepat & Ringan**: Sangat efisien untuk data teks dimensi tinggi.
  2.  **Performa Stabil**: Seringkali mengungguli model kompleks (seperti Neural Network) pada dataset berukuran kecil hingga menengah.
- **Multinomial Variant**: Varian khusus yang cocok untuk fitur berupa frekuensi kata (seperti dalam klasifikasi teks).

### 4. Hyperparameter Tuning (GridSearch)
Kami tidak menebak parameter secara acak. Fitur **GridSearchCV** digunakan untuk mencari kombinasi terbaik secara otomatis:
- `alpha` (Laplace Smoothing): Menangani kata yang belum pernah muncul di data training.
- `ngram_range`: Menentukan apakah menggunakan satu kata atau kombinasi kata.

---

## 📊 Hasil & Evaluasi
Model dievaluasi menggunakan metrik standar klasifikasi:
- **Akurasi**: Persentase prediksi yang benar dari total data.
- **Confusion Matrix**: Tabel yang menunjukkan detail kesalahan prediksi (e.g., berapa kali Negatif diprediksi sebagai Positif).
- **Explainability**: Sistem dilengkapi fitur untuk menampilkan kata-kata yang memiliki bobot *log-probability* tertinggi dalam menentukan keputusan model.

---

## 🚀 Fitur Aplikasi

### 1. Single Prediction & Explainer
Input satu kalimat, dapatkan hasil prediksi beserta **Word Contribution Analysis** (kata mana yang memberi skor positif/negatif).

### 2. Batch Analysis
Upload file CSV berisi ratusan ulasan, sistem akan memprediksi semuanya sekaligus dan menyediakan tombol download hasil.

### 3. Model Insights
Dasbor visual untuk memantau performa model secara transparan (bukan *black-box*).

---

## 🛠️ Cara Menjalankan

### Prasyarat
- Python 3.10+
- Library: `scikit-learn`, `streamlit`, `pandas`, `Sastrawi`, `matplotlib`, `seaborn`, `wordcloud`.

### Langkah-langkah
1. **Instalasi**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Training Model** (Wajib dilakukan sekali atau setelah update data):
   ```bash
   python -m src.model
   ```
   *(Atau double-click `train.bat`)*
3. **Jalankan Aplikasi Web**:
   ```bash
   streamlit run app.py
   ```
   *(Atau double-click `run_app.bat`)*

---

## 📁 Struktur Data CSV
Jika ingin menggunakan data sendiri untuk Training atau Batch Analysis, gunakan format ini:
```csv
text,label
"Barang bagus banget!",positif
"Pengiriman lama sekali.",negatif
```
*(Kolom `label` opsional untuk Batch Analysis, wajib untuk Training)*

---

## 👨‍💻 Tech Stack
- **Core**: Python
- **GUI**: Streamlit
- **Machine Learning**: Scikit-Learn (MultinomialNB)
- **NLP**: NLTK, Sastrawi
- **Viz**: Matplotlib, WordCloud
