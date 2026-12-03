# UTS Computer Vision: Sistem Penghitung Buah Jeruk (Classical CV)

**Nama:** [isi] · **NIM:** [isi] · **Kelas:** [isi] · **Pengerjaan:** individu

## 0. Cara pakai file ini (baca dulu)

1. Buat folder `uts_jeruk`, lalu salin 5 file dari **Bagian 11** dengan nama yang sama persis.
2. Buka terminal di folder itu dan jalankan:
   ```bash
   pip install -r requirements.txt
   python buat_dataset.py                       # membuat 50 citra + ground truth
   python evaluasi.py                           # tuning, metrik, ablation (beberapa menit)
   python demo.py data/test/menempel_00.png --tampil
   ```
3. Cocokkan angka di terminal dengan laporan ini. Angka di sini diperoleh dengan Python 3.13, OpenCV 5.0.0, NumPy 2.5.3. Di versi lain bisa sedikit berbeda; kalau beda, **pakai angkamu sendiri**. Waktu proses tergantung laptop.
4. Buat slide dari Bagian 8, latihan demo dari Bagian 9, hafalkan konsep di Bagian 10.

## 1. Definisi masalah

- **Masalah:** menghitung jumlah buah jeruk pada citra meja secara otomatis.
- **Input:** citra warna 700 × 450 piksel.
- **Output:** jumlah buah dan bounding box tiap buah.
- **Target keberhasilan** pada data test: MAE ≤ 0,5 buah per citra dan F1 ≥ 0,90 (IoU box ≥ 0,5).
- **Asumsi:** kamera tegak lurus dengan jarak tetap, buah berwarna kuning-oranye, latar gelap, tumpang tindih hanya ringan.
- **Batasan:** tanpa deep learning atau model pretrained.

## 2. Dataset

Dataset **sintetis**, dibuat sendiri oleh `buat_dataset.py` dengan seed tetap.

| Split | Jumlah | Per kondisi | Seed | Fungsi |
|---|---|---|---|---|
| Validasi | 20 citra | 4 | 10 | memilih parameter |
| Test | 30 citra (159 buah) | 6 | 2026 | evaluasi akhir |

| Kondisi | Isi | Yang diuji |
|---|---|---|
| normal | buah terpisah, noise ringan | kasus dasar |
| noise | noise Gaussian σ = 18 | ketahanan terhadap noise |
| redup | kecerahan dikali 0,38–0,62 | pencahayaan |
| menempel | pasangan buah bersentuhan atau sedikit tumpang tindih | occlusion |
| pengecoh | dua persegi panjang oranye | false positive |

Semua citra juga berisi bintik oranye kecil. **Ground truth** (jumlah, bounding box, mask) dihasilkan otomatis oleh generator, bukan anotasi manual. Box dan mask mengikuti lingkaran buah; tangkai tidak dihitung.

## 3. Pipeline dan alasan metode

```
Citra → Gaussian blur → HSV threshold → Opening + Closing
      → Distance transform + Watershed → Filter area & sirkularitas → Jumlah + bounding box
```

| Tahap | Parameter | Alasan |
|---|---|---|
| Gaussian blur | 5 × 5 | meredam noise sebelum threshold |
| HSV threshold | H 5–27, S 130–255, V 50–255 | warna (H) terpisah dari kecerahan (V) |
| Opening | kernel elips 9 × 9 | menghapus bintik kecil |
| Closing | kernel elips 9 × 9 | menutup lubang atau celah kecil |
| Distance transform + watershed | jendela puncak 31 × 31, rasio 0,6 | memisahkan buah menempel |
| Filter area | ≥ 1500 piksel | membuang sisa noise |
| Filter sirkularitas 4πA/P² | ≥ 0,55 | buah bulat, benda memanjang ditolak |

**Cara pemisahan buah menempel:** distance transform memberi tiap piksel jaraknya ke latar, sehingga pusat buah menjadi puncak. Tiap puncak dijadikan penanda, lalu label "ditumbuhkan" dari jarak tinggi ke rendah (watershed berbasis penanda, ditulis sendiri di fungsi `_banjiri`).

## 4. Pemilihan parameter (hanya data validasi)

Grid search 243 kombinasi: S min {60, 95, 130}, V min {50, 90, 130}, kernel {3, 5, 9}, area min {500, 900, 1500}, rasio jarak {0,5; 0,6; 0,7}. Urutan pemilihan: MAE terkecil, lalu F1, lalu IoU mask tertinggi. Ada 9 kombinasi dengan MAE 0 dan F1 1,000, sehingga pemenangnya ditentukan oleh IoU.

| Konfigurasi | S min | V min | Kernel | Area min | MAE | Precision | Recall | F1 | IoU mask |
|---|---|---|---|---|---|---|---|---|---|
| A | 60 | 50 | 3 | 500 | 0,800 | 0,894 | 0,933 | 0,913 | 0,857 |
| **B (dipilih)** | **130** | **50** | **9** | **1500** | **0,000** | **1,000** | **1,000** | **1,000** | **0,958** |
| C | 130 | 130 | 9 | 1500 | 0,650 | 1,000 | 0,856 | 0,922 | 0,784 |

C kehilangan banyak buah (recall turun) karena V min 130 terlalu tinggi untuk citra redup.

Parameter tetap (tidak di-tuning): blur 5, H 5–27, sirkularitas 0,55, jendela puncak 31.

## 5. Hasil evaluasi (data test)

**Definisi:** TP = box prediksi cocok dengan box ground truth (IoU ≥ 0,5, satu lawan satu); FP = prediksi tanpa pasangan; FN = buah yang tidak ditemukan.

| Kondisi | Citra | MAE | TP | FP | FN | Precision | Recall | F1 | IoU mask |
|---|---|---|---|---|---|---|---|---|---|
| normal | 6 | 0,000 | 30 | 0 | 0 | 1,000 | 1,000 | 1,000 | 0,957 |
| noise | 6 | 0,000 | 35 | 0 | 0 | 1,000 | 1,000 | 1,000 | 0,958 |
| redup | 6 | 0,000 | 33 | 0 | 0 | 1,000 | 1,000 | 1,000 | 0,958 |
| menempel | 6 | 0,000 | 29 | 0 | 0 | 1,000 | 1,000 | 1,000 | 0,943 |
| pengecoh | 6 | 0,667 | 32 | 4 | 0 | 0,889 | 1,000 | 0,941 | 0,912 |
| **Semua** | **30** | **0,133** | **159** | **4** | **0** | **0,975** | **1,000** | **0,988** | **0,946** |

Waktu proses rata-rata sekitar 5 ms per citra. Target (MAE ≤ 0,5 dan F1 ≥ 0,90) **tercapai**.

**Hitungan manual** (siapkan untuk ditanya):
- MAE = (2 + 1 + 1 + 0 + … + 0) / 30 = 4/30 = **0,133**
- Precision = 159 / (159 + 4) = **0,975**
- Recall = 159 / (159 + 0) = **1,000**
- F1 = 2·159 / (2·159 + 4 + 0) = 318/322 = **0,988**

## 6. Ablation study (data test, tahap ditambahkan bertahap)

| Varian | MAE | FP | FN | F1 | IoU mask |
|---|---|---|---|---|---|
| HSV saja | 2830,733 | 84941 | 19 | 0,003 | 0,839 |
| + blur | 80,700 | 2440 | 19 | 0,102 | 0,865 |
| + morfologi | 0,733 | 15 | 19 | 0,892 | 0,923 |
| + filter area | 0,733 | 15 | 19 | 0,892 | 0,923 |
| + filter sirkularitas | 0,433 | 6 | 19 | 0,918 | 0,959 |
| + watershed (lengkap) | 0,133 | 4 | 0 | 0,988 | 0,946 |

- Blur dan morfologi paling besar mengurangi deteksi palsu.
- Filter area **tidak menambah perbaikan** setelah morfologi pada data ini; fungsinya hanya pengaman.
- Watershed menghilangkan seluruh 19 FN, tetapi IoU mask turun sedikit (0,959 → 0,946).

## 7. Analisis kegagalan dan keterbatasan

Contoh gagal: `pengecoh_00` (asli 4, terdeteksi 6), `pengecoh_02` (5 → 6), `pengecoh_04` (7 → 8). Contoh berhasil: `noise_05` (7 → 7). Setelah `evaluasi.py` dijalankan, gambarnya ada di folder `hasil/`:

![Contoh gagal](hasil/pengecoh_00/5_hasil.png)
![Contoh berhasil](hasil/noise_05/5_hasil.png)

**Penyebab:** persegi panjang pengecoh yang utuh punya sirkularitas sekitar 0,48 (< 0,55) sehingga seharusnya ditolak. Watershed memotongnya, dan potongannya punya sirkularitas sekitar 0,60–0,63 sehingga lolos.

| Kondisi | MAE tanpa watershed | MAE dengan watershed |
|---|---|---|
| menempel | 2,167 | 0,000 |
| pengecoh | 0,000 | 0,667 |

Jadi ada **trade-off**: watershed menolong buah menempel tetapi merugikan kasus pengecoh.

**Keterbatasan:**
- Data sintetis (warna seragam, bentuk bulat sempurna), sehingga hasil pada foto asli kemungkinan lebih rendah.
- Validasi (MAE 0) terlalu kecil untuk memunculkan kegagalan yang muncul di test.
- Parameter area dan jendela puncak bergantung pada ukuran buah dan jarak kamera.
- Tumpang tindih berat, latar oranye, atau jeruk hijau belum ditangani.

**Perbaikan lanjutan (belum diuji):** cek bentuk komponen sebelum watershed (misalnya solidity atau aspect ratio), tambah data validasi, dan uji pada foto asli beranotasi manual. Perbaikan ini harus dinilai dengan data test baru.

**Catatan proses:** versi awal pemisahan watershed gagal pada buah menempel (recall 0,314 pada kondisi itu di test awal). Bagian pertumbuhan label ditulis ulang, rasio jarak dimasukkan ke grid search, dan evaluasi akhir memakai data test baru (seed 2026).

**Kesimpulan:** pipeline classical CV ini memenuhi target pada data sintetis (MAE 0,133; F1 0,988), dengan kelemahan utama pada benda oranye memanjang.

## 8. Isi slide (9 slide)

1. **Judul:** Penghitung Buah Jeruk dengan Classical CV; nama, NIM. Masalah dan target (Bagian 1).
2. **Dataset:** tabel split dan kondisi, satu contoh citra + mask ground truth.
3. **Pipeline:** diagram blok Bagian 3.
4. **Alasan dan parameter:** tabel Bagian 3.
5. **Hasil antara:** gambar `1_blur` sampai `5_hasil` dari `hasil/demo/menempel_00/`.
6. **Tuning:** tabel A/B/C.
7. **Hasil test:** tabel per kondisi.
8. **Ablation dan kegagalan:** tabel Bagian 6 dan gambar `pengecoh_00`.
9. **Kesimpulan, keterbatasan, sumber, dan penggunaan AI.**

## 9. Naskah presentasi dan demo (12 menit + 3 menit tanya jawab)

**Masalah dan dataset (2 menit):** "Proyek saya menghitung jumlah jeruk pada citra. Outputnya jumlah dan lokasi buah. Datanya sintetis, 20 citra validasi dan 30 citra test, dengan lima kondisi: normal, noise, redup, menempel, dan pengecoh."

**Pipeline (3 menit):** "Citra saya blur untuk meredam noise, ubah ke HSV, lalu threshold warna oranye. Opening menghapus bintik dan closing menutup celah. Buah menempel dipisahkan dengan distance transform dan watershed. Terakhir komponen disaring berdasarkan luas dan kebulatan, lalu dihitung."

**Live demo (4 menit):**
```bash
python demo.py data/test/normal_00.png --tampil     # asli 5
python demo.py data/test/redup_00.png --tampil      # asli 3
python demo.py data/test/menempel_00.png --tampil   # asli 7
python demo.py data/test/pengecoh_00.png --tampil   # asli 4, terdeteksi 6 (sengaja ditunjukkan)
```
Tekan sembarang tombol pada jendela gambar untuk menutup.

**Hasil dan kegagalan (3 menit):** "Pada 30 citra test, MAE 0,133 dan F1 0,988. Kegagalannya pada pengecoh: watershed memotong persegi panjang sehingga potongannya lolos filter bentuk."

**Checklist sebelum hari-H:** dependensi terpasang, demo jalan tanpa internet, screenshot atau rekaman layar cadangan, slide dan kode siap.

## 10. Persiapan tanya jawab

| Pertanyaan | Jawaban |
|---|---|
| Kenapa HSV, bukan RGB? | Hue memisahkan warna dari kecerahan. Tetap tidak kebal cahaya, makanya S dan V juga diatur. |
| Kenapa opening dan closing? | Opening (erosi lalu dilasi) menghapus noise kecil. Closing (dilasi lalu erosi) menutup lubang atau celah kecil. |
| Kenapa area minimum 1500? | Terpilih dari grid search validasi. Radius buah minimal 30 (sekitar 2800 piksel), bintik jauh lebih kecil. |
| Kenapa V minimum 50? | Citra redup menurunkan V; batas 130 membuat banyak buah hilang (konfigurasi C). |
| Kalau buah menempel? | Distance transform mencari pusat, watershed membagi wilayah. |
| Kenapa validasi dan test dipisah? | Supaya parameter tidak disesuaikan ke data penilaian. |
| Apakah MAE 0 berarti semua benar? | Belum tentu; satu FP dan satu FN bisa saling menutupi. Karena itu saya hitung juga Precision, Recall, dan IoU. |
| Kenapa tidak cukup satu gambar? | Tidak mewakili variasi cahaya, noise, occlusion, dan latar. |
| Tahap paling berisiko? | Watershed dan threshold; dibuktikan lewat ablation dan perbandingan konfigurasi. |

**Soal hitungan latihan:**
- Piksel H=18, S=160, V=210 dengan batas H 5–27, S ≥ 130, V ≥ 50: ketiganya lolos, mask = 255.
- Area [18, 35, 920, 1120, 2010, 2400] dengan batas 1500: yang lolos 2 komponen.
- Erosi blok 3×3 dengan kernel 3×3: tersisa 1 piksel.
- Prediksi 80 piksel, ground truth 100, irisan 60: IoU = 60/120 = 0,50.
- TP=12, FP=3, FN=5: P = 0,800; R = 0,706; F1 = 0,750.
