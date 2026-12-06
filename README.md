# Hand Effects - Trend TikTok (`trend_tiktok.py`)

Program kamera interaktif berbasis Python yang mendeteksi gestur tangan secara *real-time* dan memunculkan berbagai efek visual seru untuk konten TikTok / video pendek.

---

## ✨ Daftar Efek Gestur Tangan

| Gestur Tangan | Efek yang Muncul |
| :--- | :--- |
| 🫶 **Love** (1 tangan: ujung jempol & telunjuk bertemu, atau **Love 2 tangan**) | Muncul banyak hati merah imut & kilauan di sekitar tangan |
| 👎 **Jempol ke Bawah** (hanya jempol mengarah ke bawah) | Efek hujan deras realistis dengan kabut, cipratan air, & petir |
| 🤘 **Metal / Rock** (telunjuk & kelingking terangkat) | Efek disko *aesthetic* (lampu neon, bokeh, & laser di belakang badan) |

> **Tips:** Gunakan **2 tangan** sekaligus untuk efek hujan atau disko yang lebih ramai!

---

## 🛠️ Panduan Instalasi untuk Pemula (Windows)

Program ini dibuat dan diuji menggunakan **Python 3.10.11**. Ikuti langkah-langkah berikut secara berurutan:

### 1. Install Python 3.10.11
1. Buka halaman resmi Python 3.10.11 di browser:  
   https://www.python.org/downloads/release/python-31011/
2. Gulir ke bagian paling bawah (**Files**), lalu download **Windows installer (64-bit)**.
3. Buka file installer yang sudah di-download.
4. **PENTING!** Di halaman awal installer, **centang kotak `Add python.exe to PATH`** di bagian paling bawah sebelum klik **Install Now**.
5. Tunggu proses instalasi selesai, lalu klik **Close**.

### 2. Cek Instalasi Python
1. Tekan tombol `Windows + R`, ketik `cmd`, lalu tekan **Enter** untuk membuka Command Prompt.
2. Ketik perintah berikut dan tekan **Enter**:
   ```bash
   python --version
   ```
3. Pastikan muncul tulisan:
   ```text
   Python 3.10.11
   ```
   *(Jika muncul error `'python' is not recognized`, ulangi instalasi Python dan pastikan kotak **Add python.exe to PATH** dicentang.)*

### 3. Buka Folder Project di Terminal / CMD
Masuk ke folder tempat file `trend_tiktok.py` berada. Contohnya jika berada di folder `Dokumen\Trend Tiktok`:
```bash
cd "C:\Users\Irfan Lukmanul Hakim\OneDrive\Dokumen\Trend Tiktok"
```
*(Sesuaikan alamat folder di atas dengan lokasi penyimpanan di komputer Anda. Cara cepat: buka foldernya di File Explorer, klik kolom alamat di atas, ketik `cmd`, lalu tekan **Enter**.)*

### 4. Install Library yang Dibutuhkan
Di dalam terminal yang sama, jalankan perintah ini untuk meng-install OpenCV, MediaPipe, dan NumPy:
```bash
pip install opencv-python mediapipe==0.10.14 numpy
```
*(Disarankan memakai `mediapipe==0.10.14` agar kompatibel dengan fitur deteksi tangan di script ini.)*  
Tunggu hingga proses download dan instalasi selesai (pastikan koneksi internet aktif).

---

## ▶️ Cara Menjalankan Program

Setelah semua library ter-install, jalankan perintah berikut di terminal:
```bash
python trend_tiktok.py
```

### Langkah 1: Pilih Kamera
Saat pertama kali dijalankan, jendela **Pilih Kamera** akan muncul:
- `n` / `p` : Ganti ke kamera berikutnya / sebelumnya (jika punya lebih dari 1 kamera / webcam)
- `b` : Ganti backend kamera (`MSMF` / `DSHOW` / `AUTO`) — coba tekan `b` jika kamera masih hitam
- `f` : Ganti format video (`default` / `MJPG` / `YUY2`)
- `r` : Ganti resolusi kamera (`640x480`, `1280x720`, `1920x1080`)
- `ENTER` atau `SPASI` : Mulai menggunakan kamera yang tampil
- `q` : Keluar dari program

### Langkah 2: Kontrol Saat Efek Berjalan
Saat jendela **Hand Effects** sudah terbuka, Anda bisa memakai tombol keyboard berikut:
- `f` : Masuk / keluar mode layar penuh (*fullscreen*)
- `+` atau `-` : Memperbesar / memperkecil ukuran jendela
- `c` : Kembali ke menu **Pilih Kamera**
- `q` : Keluar / menutup program

---

## ❓ Masalah yang Sering Terjadi (Troubleshooting)

1. **Layar kamera hitam atau muncul tulisan `"Tidak ada gambar dari pengaturan ini"`**
   - Tekan tombol `n` untuk mencoba indeks kamera lain, atau tekan `b` untuk mengganti backend ke `DSHOW` / `AUTO`.
   - Pastikan kamera tidak sedang dipakai oleh aplikasi lain (seperti Zoom, OBS, atau Google Meet).

2. **Error saat `pip install mediapipe`**
   - Pastikan Anda memakai **Python 3.10.11** (64-bit). Versi Python yang terlalu baru (misalnya 3.12+) atau 32-bit terkadang belum didukung oleh beberapa versi `mediapipe`.

3. **Program terasa agak lambat / patah-patah**
   - Di dalam file `trend_tiktok.py`, Anda bisa mengubah `MODEL_COMPLEXITY = 1` menjadi `0`, atau mengecilkan `DISPLAY_WIDTH`.
