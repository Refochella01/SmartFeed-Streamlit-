# 🐄 SmartFeed — Sistem Optimasi Pakan & Prediksi Pertumbuhan Sapi Potong

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn%20%7C%20XGBoost-orange)
![Optimization](https://img.shields.io/badge/Optimization-PuLP%20Linear%20Programming-green)
![GenAI](https://img.shields.io/badge/GenAI-Google%20Gemini%20API-purple?logo=google)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

**SmartFeed** adalah sistem pendukung keputusan (*Decision Support System*) berbasis **Machine Learning**, **Linear Programming**, dan **Generative AI (Agentic Chatbot)** yang dirancang untuk membantu peternak sapi potong menekan biaya pakan harian tanpa mengorbankan kecukupan gizi ternak. Proyek ini merupakan bagian dari *DSGA Capstone Project (Celerates Acceleration Mastery Program Batch 5)*.

---

## 📸 Preview / Demo

> *Catatan: Ganti bagian placeholder di bawah ini dengan tangkapan layar (screenshot) antarmuka Streamlit atau tautan demo aplikasi Anda.*

- **Live Demo:** `[Tautan Aplikasi Streamlit Anda di sini]`
- **5 Menu Utama Aplikasi:**
  1. *Dashboard Utama*
  2. *Optimasi Ransum (PuLP)*
  3. *Prediksi Pertumbuhan (ML)*
  4. *Agentic Chatbot AI*
  5. *Repositori Dataset (4 Clean)*

---

## ✨ Fitur Utama (Features)

1. **Optimasi Kombinasi & Biaya Pakan (*Least-Cost Ration Formulation*)**
   - Menghitung resep campuran 7 bahan pakan lokal Indonesia (Rumput Gajah/Odot, Jerami Padi, Dedak Padi/Bekatul, Onggok Singkong, Bungkil Kedelai/SBM, Bungkil Kelapa/Kopra, dan Jagung Pipil/Giling) dengan **biaya harian paling minimum**.
   - Memastikan kecukupan nutrisi harian (DMI, Protein Kasar/CP, Energi/TDN, Kalsium, Fosfor) berdasarkan standar **NRC (*Nutrient Requirements of Beef Cattle*)**, menjaga kesehatan pencernaan (rumen), serta mendukung batas anggaran harian peternak.
   - Mengonversi hasil kalkulasi bahan kering (*Dry Matter*) ke takaran berat segar (*As-Fed* dalam kg) yang siap ditimbang langsung di kandang, lengkap dengan fitur ekspor resep (CSV & TXT).
2. **Prediksi Pertumbuhan Sapi (*Average Daily Gain* / ADG)**
   - Memprediksi laju pertambahan bobot harian (kg/hari), proyeksi bobot akhir sapi, dan *Cost per Gain* menggunakan algoritma **Random Forest Regressor** (terpilih sebagai model terbaik setelah dibandingkan dengan *Linear Regression* dan *XGBoost Regressor*).
   - Menggunakan 10 fitur model: **7 input langsung dari pengguna** (bobot awal, durasi penggemukan, dosis suplemen, suhu, kelembapan, curah hujan, dan NDVI) serta **3 fitur yang dihitung otomatis** oleh sistem (`THI`, `ATTENDANCE_RATE`, dan `TOTAL_DAYS`).
3. **Asisten Virtual AI (*LLM Agentic Chatbot*)**
   - Chatbot interaktif berbasis **Google Gemini API (`gemini-2.5-flash`)** dengan arsitektur *Agentic* (*Automatic Function Calling*) yang terhubung langsung dengan 4 *tools* komputasi:
     - `optimasi_kombinasi_pakan`: Eksekusi solver PuLP secara *real-time*.
     - `prediksi_pertumbuhan_sapi`: Eksekusi model Machine Learning `best_adg_model.joblib`.
     - `cari_nutrisi_dan_sni`: Pencarian profil gizi (Feedipedia) beserta validasi syarat mutu pakan konsentrat sesuai pedoman **SNI 3148-2:2017** (Kementan).
     - `ubah_harga_pakan`: Memperbarui referensi harga pasar bahan pakan lokal secara dinamis melalui percakapan.

---

## 🛠️ Teknologi yang Digunakan (Tech Stack)

- **Bahasa Pemrograman:** Python 3.10+
- **Data Processing & Parsing:** Pandas, NumPy, PDFPlumber, OpenPyXL
- **Visualisasi Data:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `LinearRegression`, `GridSearchCV`), XGBoost, Joblib
- **Mathematical Optimization:** PuLP (`PULP_CBC_CMD` Linear Programming Solver)
- **Generative AI:** Google GenAI SDK (`google-genai`), Python-Dotenv
- **Web Framework / Deployment:** Streamlit (`app.py`, `engine.py`, `styles.py`)

---

## 📊 Sumber Dataset

1. **Mendeley Cattle Supplementation & Weight (`Complete_Dataset.csv`):** Data historis performa bobot sapi, dosis suplemen, dan kondisi mikroklimat untuk pelatihan model ML.
2. **Feedipedia (`nutrisi_pakan_smartfeed.csv`):** Database komposisi nutrisi asli 7 bahan pakan ternak lokal Indonesia.
3. **Standar NRC Sapi Potong (`NRC.pdf` - MP391):** Tabel kebutuhan nutrisi harian minimum berdasarkan bobot badan dan target ADG.
4. **Pedoman SNI 3148-2:2017 (`sni_3148_2_2017_sapi_potong.csv`):** Standar mutu pakan konsentrat sapi potong dari Kementerian Pertanian RI.

---

## ⚠️ Artefak Model Wajib

Fitur **Prediksi Pertumbuhan (ML)** dan *tool* prediksi pada **Agentic Chatbot AI** membutuhkan file model terlatih berikut agar dapat berjalan dengan akurat (tidak menggunakan rumus perkiraan manual):
- `models/best_adg_model.joblib`
- `models/model_metadata.json`

Pastikan folder `models/` berada di direktori utama (*root*) proyek. Jika file tersebut belum tersedia, jalankan seluruh sel pada notebook *training* hingga tahap penyimpanan artefak selesai.

---

## 🚀 Cara Instalasi & Menjalankan (Getting Started)

Ikuti langkah-langkah berikut untuk menjalankan proyek ini di komputer lokal Anda:

### 1. Prerequisites
Pastikan perangkat Anda sudah terinstal:
- **Python 3.10** atau versi lebih baru
- **Google Gemini API Key** (bisa didapatkan secara gratis melalui [Google AI Studio](https://aistudio.google.com/apikey))

### 2. Installation
1. **Siapkan folder proyek:**
   Ekstrak file proyek (jika dalam bentuk `.zip`), lalu buka terminal/Command Prompt dan arahkan ke folder utama (*root*) proyek `SmartFeed`:
   ```bash
   cd path/ke/folder/SmartFeed

2. **Buat dan aktifkan virtual environment (disarankan):**
   ```bash
   python -m venv venv
   # Untuk Windows:
   venv\Scripts\activate
   # Untuk macOS/Linux:
   source venv/bin/activate
   ```

3. **Instal seluruh library yang dibutuhkan:**
   ```bash
   pip install "numpy>=2.0.0" "pandas>=2.2.0" "matplotlib>=3.9.0" "seaborn>=0.13.0" "plotly>=5.20.0" "scikit-learn>=1.5.0" "xgboost>=2.1.0" "pulp<4" "pdfplumber>=0.11.0" "joblib>=1.4.0" "google-genai>=1.0.0" "python-dotenv>=1.0.0" "openpyxl>=3.1.0" "streamlit>=1.38.0"
   ```

4. **Konfigurasi Environment Variable (`.env`):**
   Buat file baru bernama `.env` pada folder utama (*root directory*) proyek—atau salin dan ubah nama file `.env.example` menjadi `.env`—lalu masukkan API Key Gemini Anda:
   ```env
   GEMINI_API_KEY="isi_dengan_api_key_gemini_anda"
   ```

### 3. Usage
* Menjalankan Pipeline Notebook (Eksperimen, Training Model & Validasi Artefak):
Buka file Code_Project_Celerates.ipynb menggunakan Jupyter Notebook atau VS Code, lalu jalankan seluruh sel secara berurutan untuk menghasilkan 4 dataset bersih di dataset/processed/ dan model terbaik (models/best_adg_model.joblib).

* **Menjalankan Aplikasi Web Streamlit:**
  ```bash
  streamlit run app.py
  ```
  Aplikasi akan otomatis terbuka di browser Anda pada alamat `http://localhost:8501`.