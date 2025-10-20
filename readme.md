# 🕵️ Sistem Deteksi Barang Tertinggal

Aplikasi ini adalah sebuah prototipe sistem cerdas yang mampu menganalisis rekaman video CCTV untuk mendeteksi objek (khususnya tas atau koper) yang kemungkinan tertinggal oleh pemiliknya. Proyek ini menggunakan model deteksi objek **YOLOv8** untuk identifikasi dan pelacakan, serta dibangun dengan antarmuka web interaktif menggunakan **Streamlit**.

## ✨ Fitur Utama

- **Deteksi Objek Real-time:** Mengidentifikasi dan melacak `person`, `backpack`, `handbag`, dan `suitcase` dalam video.
- **Pelacakan Multi-Objek:** Setiap objek yang terdeteksi diberikan ID unik yang konsisten selama terlihat di layar.
- **Logika Asosiasi Cerdas:** Secara otomatis menghubungkan barang dengan orang terdekatnya berdasarkan jarak.
- **Deteksi "Barang Tertinggal":** Memulai timer saat sebuah barang tidak lagi berasosiasi dengan siapa pun dan memicu peringatan jika timer melebihi ambang batas.
- **Antarmuka Web Interaktif:** Pengguna dapat dengan mudah mengunggah video dan melihat hasil analisis dalam format galeri yang visual.
- **Penyimpanan Bukti:** Secara otomatis menyimpan potongan gambar dari barang yang tertinggal beserta timestamp deteksinya.

---

## 🛠️ Tumpukan Teknologi (Tech Stack)

- **Bahasa Pemrograman:** Python 3.9+
- **Deteksi Objek:** Ultralytics YOLOv8
- **Framework Web App:** Streamlit
- **Pemrosesan Gambar & Video:** OpenCV

---

## ⚙️ Cara Menjalankan Proyek

Untuk menjalankan aplikasi ini di komputer lokal Anda, ikuti langkah-langkah berikut:

### 1. Prasyarat

Pastikan Anda memiliki **Python 3.9** atau versi yang lebih baru terpasang di sistem Anda.

### 2. Instalasi

**a. Siapkan Folder Proyek**

Pastikan semua file proyek (`app.py`, `vision_core.py`, `requirements.txt`, dll.) dan folder (`videos/`, `left_items_images/`) berada dalam satu folder utama. Buka terminal atau Command Prompt langsung di dalam folder utama tersebut.

**b. Buat dan Aktifkan Virtual Environment**

- **Windows:**
  ```bash
  python -m venv .venv
  .\.venv\Scripts\activate
  ```

- **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

**c. Install Semua Dependensi**

Gunakan file `requirements.txt` yang sudah disediakan untuk meng-install semua library yang diperlukan.
```bash
pip install -r requirements.txt
```

### 3. Menjalankan Aplikasi

Setelah instalasi selesai, jalankan perintah berikut dari terminal di direktori utama proyek:

```bash
streamlit run app.py
```

Aplikasi akan otomatis terbuka di browser default Anda.

---

## 📂 Struktur Proyek

```
nama-folder-proyek/
│
├── left_items_images/      # Folder output untuk gambar barang tertinggal
├── videos/                 # Folder untuk menyimpan video uji
│
├── app.py                  # Kode utama untuk antarmuka Streamlit (Frontend)
├── vision_core.py          # Logika inti pemrosesan video & deteksi (Backend)
├── requirements.txt        # Daftar library Python yang dibutuhkan
└── README.md               # File ini
```

---

## 🔧 Konfigurasi

Anda dapat menyesuaikan sensitivitas deteksi dengan mengubah konstanta di dalam file `vision_core.py`:

- `DISTANCE_THRESHOLD`: Jarak maksimum (dalam piksel) antara orang dan barang untuk dianggap berasosiasi. **Perkecil** nilainya jika terjadi banyak salah asosiasi.
- `LEFT_ITEM_THRESHOLD`: Jumlah *frame* yang harus dilewati sebelum sebuah barang yang sendirian dianggap tertinggal. **Perbesar** nilainya agar tidak terlalu sensitif.