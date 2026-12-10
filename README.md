# Open-Meteo-AI-Group-15
Klasifikasi Tingkat Kualitas Udara Berdasarkan Data Open-Meteo di DKI Jakarta Berbasis Machine Learning Menggunakan Algoritma Random Forest Project AOL AI Group 15

# Prediksi kategori US AQI Jakarta, satu jam ke depan

## Jalankan (Windows PowerShell dari folder `kode`)

Gunakan Python dengan versi dependensi pada `requirements.txt`. Jika belum terpasang, buat lingkungan lokal, misalnya `uv venv .venv --python 3.12`, lalu `uv pip install --python .venv/Scripts/python.exe -r requirements.txt`. Ganti `python` di bawah dengan `.\.venv\Scripts\python.exe` bila menggunakan lingkungan itu.

```powershell
python -B pipeline.py acquire
python -B pipeline.py run
python -B -m unittest -v
python -B pipeline.py predict --origin 2026-11-28T23:00
```

`acquire` mengunduh Jan–Okt per bulan dari API publik [Open-Meteo Air Quality](https://open-meteo.com/en/docs/air-quality-api), lalu menyalin byte JSON November dari `../../jakarta_tanpa_key/hasil/mentah.json`; tidak menulis ke sumber. Cache lengkap disertakan. Jika cache tersedia, `acquire` hanya memvalidasinya; `run`, `predict`, dan tes tidak memerlukan jaringan. Untuk unduh ulang satu bulan, pindahkan pasangan JSON data dan metadata bulan itu sebelum `acquire`. `predict` memakai lag dari arsip, bukan feed langsung. Tanpa `--origin`, gunakan jam terakhir arsip. Muat hanya `rf.pkl` yang dibuat sendiri.

## Data dan desain uji

Sumber: Copernicus Atmosphere Monitoring Service (CAMS) melalui Open-Meteo. Estimasi model pada permintaan (-6.2, 106.85), grid respons (-6.199997, 106.899994); bukan sensor stasiun, IQAir, atau rata-rata Jakarta. Semua waktu WIB (UTC+7). Setiap respons diperiksa terhadap slot per jam berurutan, grid, zona, satuan, dan panjang kolom. URL, waktu unduh, serta SHA-256 tersimpan per bulan.

Target = kategori `us_aqi` pada jam T, dibulatkan `floor(AQI+0.5)` mengikuti arsip lokal. Kode 0–5: Baik (≤50), Sedang (51–100), Tidak sehat bagi kelompok sensitif (101–150), Tidak sehat (151–200), Sangat tidak sehat (201–300), Berbahaya (>300). Empat polutan (PM2.5, PM10, NO₂, O₃; µg/m³) dan US AQI diambil dari T−1, T−2, T−3, T−24 jam. Waktu prediksi T−1. Lag dicari berdasarkan timestamp; tanpa imputasi, interpolasi, shuffle, maupun fitur dari jam target.

Split berdasarkan waktu **target**: Januari–Oktober latih; 1–28 November uji. Dari 7.968 jam mentah, hanya 24 jam awal tidak punya riwayat cukup; 7.272 contoh latih, 672 uji. Jam terakhir Oktober sah sebagai masukan prediksi pertama November. Model tetap selama uji; sesudah setiap jam berlalu, nilainya boleh dipakai pada prediksi berikutnya. RF: 200 pohon, `min_samples_leaf=2`, seed 42, tanpa tuning pada uji. Persistensi menyalin kategori T−1; modus adalah kelas terbanyak pada latih saja. Audit temporal tidak membuktikan ketersediaan saat penerbitan CAMS: ini uji retrospektif dengan asumsi fitur jam origin telah tersedia, bukan validasi operasional real-time.

## Kontrak keluaran

- `data/mentah/`: JSON asli dan metadata per bulan. `data/olahan/fitur.csv`: waktu origin/target, split, fitur, kelas; `eksklusi.csv`: alasan per target; `prediksi.csv`: aktual dan ketiga prediksi pada jam uji identik.
- `hasil/hasil.json`: distribusi, audit split, akurasi, balanced accuracy (rerata recall kelas aktual), macro-F1 atas kelas aktual pada uji, weighted-F1 berbobot support, dan matriks tetap 6×6 (baris aktual, kolom prediksi).
- `hasil/distribusi.png`, `hasil/*_matriks.png`, `hasil/rf.pkl`: grafik distribusi, matriks per metode, dan model untuk CLI.
- `test_pipeline.py`: uji batas kategori, perubahan data masa depan, gap, kesesuaian setiap baris fitur dengan data mentah, identitas baseline, hitung ulang matriks dan akurasi, serta validitas PNG.

Pada blok uji hanya kelas 2 dan 3 muncul. Skor bukan bukti kemampuan mendeteksi kelas lain atau generalisasi lintas lokasi.
