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

## 11. Kode lengkap

### `requirements.txt`

```text
opencv-python
numpy
```

### `buat_dataset.py`

```python
"""Membuat dataset SINTETIS + ground truth (seed tetap, bisa direproduksi)."""
import json
from pathlib import Path
import cv2
import numpy as np

W, H = 700, 450
KONDISI = ["normal", "noise", "redup", "menempel", "pengecoh"]

def buat_citra(kondisi, rng):
    img = np.full((H, W, 3), (60, 65, 70), np.uint8)
    for _ in range(int(rng.integers(60, 120))):          # bintik oranye kecil
        p = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        cv2.circle(img, p, int(rng.integers(1, 4)), (40, 130, 220), -1)

    target = int(rng.integers(3, 8))
    buah, coba = [], 0
    while len(buah) < target and coba < 3000:
        coba += 1
        r = int(rng.integers(30, 52))
        if kondisi == "menempel" and len(buah) % 2 == 1:  # pasangan bersentuhan
            x0, y0, r0 = buah[-1]
            a = rng.uniform(0, 2 * np.pi)
            d = (r + r0) * rng.uniform(0.82, 0.97)
            x, y = int(x0 + d * np.cos(a)), int(y0 + d * np.sin(a))
            lain = buah[:-1]
        else:
            x, y = int(rng.integers(60, W - 60)), int(rng.integers(60, H - 60))
            lain = buah
        if not (r < x < W - r and r < y < H - r):
            continue
        if all(np.hypot(x - a_, y - b_) > r + c_ + 12 for a_, b_, c_ in lain):
            buah.append((x, y, r))

    label = np.zeros((H, W), np.uint8)
    for k, (x, y, r) in enumerate(buah, 1):
        warna = (int(rng.integers(10, 45)), int(rng.integers(115, 175)), int(rng.integers(205, 245)))
        cv2.circle(img, (x, y), r, warna, -1)
        cv2.circle(img, (x - r // 3, y - r // 3), r // 6, (130, 205, 255), -1)
        cv2.line(img, (x, y - r + 4), (x + 6, y - r - 10), (40, 100, 40), 5)
        cv2.circle(label, (x, y), r, k, -1)

    if kondisi == "pengecoh":                              # benda oranye bukan buah
        for _ in range(2):
            for _c in range(200):
                x, y = int(rng.integers(10, W - 150)), int(rng.integers(10, H - 40))
                if not label[max(y - 8, 0):y + 33, max(x - 8, 0):x + 128].any():
                    cv2.rectangle(img, (x, y), (x + 120, y + 25), (30, 135, 225), -1)
                    break

    img = img.astype(np.float32)
    if kondisi == "redup":
        img *= rng.uniform(0.38, 0.62)
    sigma = 18 if kondisi == "noise" else 5
    img += rng.normal(0, sigma, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    kotak = []
    for k in range(1, len(buah) + 1):
        ys, xs = np.where(label == k)
        kotak.append([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)])
    return img, label, kotak

def main():
    for split, per_kondisi, seed in [("validasi", 4, 10), ("test", 6, 2026)]:
        rng = np.random.default_rng(seed)
        d = Path("data") / split
        d.mkdir(parents=True, exist_ok=True)
        gt = {}
        for kondisi in KONDISI:
            for i in range(per_kondisi):
                nama = f"{kondisi}_{i:02d}.png"
                img, label, kotak = buat_citra(kondisi, rng)
                cv2.imwrite(str(d / nama), img)
                cv2.imwrite(str(d / nama.replace(".png", "_mask.png")), (label > 0).astype(np.uint8) * 255)
                gt[nama] = {"kondisi": kondisi, "jumlah": len(kotak), "kotak": kotak}
        (d / "ground_truth.json").write_text(json.dumps(gt, indent=1))
        print(split, len(gt), "citra")

if __name__ == "__main__":
    main()
```

### `pipeline.py`

```python
"""Pipeline classical CV: blur -> HSV -> opening/closing -> (watershed) -> filter -> hitung."""
import cv2
import numpy as np

DEFAULT = dict(blur=5, h_min=5, h_max=27, s_min=95, v_min=90, kernel=5,
               area_min=900, sirkular_min=0.55, watershed=True, rasio_jarak=0.6)

def _banjiri(jarak, penanda, komp):
    """Watershed berbasis penanda: label tumbuh dari puncak ke tepi, hanya di dalam komponen."""
    k = np.ones((3, 3), np.uint8)
    for level in np.arange(np.floor(jarak.max()), -1, -1):
        boleh = komp & (jarak >= level)
        while True:
            tumbuh = cv2.dilate(penanda, k)
            baru = boleh & (penanda == 0) & (tumbuh > 0)
            if not baru.any():
                break
            penanda[baru] = tumbuh[baru]
    return penanda

def _komponen(mask, pisah, rasio, area_min):
    """Menghasilkan (potongan_mask, offset) tiap objek. Bila pisah=True: distance transform + watershed."""
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        x, y, w, h, luas = (int(v) for v in stat[i])
        if luas < area_min:                       # komponen kecil pasti gugur
            continue
        komp = np.pad(lab[y:y + h, x:x + w] == i, 1)
        offset = (x - 1, y - 1)
        utuh = komp.astype(np.uint8) * 255
        if not pisah:
            yield utuh, offset
            continue
        jarak = cv2.distanceTransform(utuh, cv2.DIST_L2, 5)
        # puncak lokal pada peta jarak = kandidat pusat buah
        puncak = (jarak == cv2.dilate(jarak, np.ones((31, 31), np.uint8))) & (jarak > rasio * jarak.max())
        inti = cv2.dilate(puncak.astype(np.uint8), np.ones((7, 7), np.uint8))
        inti[~komp] = 0
        m, penanda = cv2.connectedComponents(inti)
        if m <= 2:                                # hanya satu puncak
            yield utuh, offset
            continue
        penanda = _banjiri(jarak, penanda.astype(np.uint16), komp)
        for j in range(1, m):
            yield (penanda == j).astype(np.uint8) * 255, offset

def proses(img, **ubah):
    p = {**DEFAULT, **ubah}
    tahap = {}
    halus = cv2.GaussianBlur(img, (p["blur"], p["blur"]), 0) if p["blur"] else img
    tahap["1_blur"] = halus
    hsv = cv2.cvtColor(halus, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (p["h_min"], p["s_min"], p["v_min"]), (p["h_max"], 255, 255))
    tahap["2_mask_hsv"] = mask
    if p["kernel"]:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["kernel"],) * 2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    tahap["3_morfologi"] = mask

    kotak, akhir = [], np.zeros_like(mask)
    for komp, offset in _komponen(mask, p["watershed"], p["rasio_jarak"], p["area_min"]):
        kontur, _ = cv2.findContours(komp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
        if not kontur:
            continue
        c = max(kontur, key=cv2.contourArea)
        area, keliling = cv2.contourArea(c), cv2.arcLength(c, True)
        if area < p["area_min"]:
            continue
        if p["sirkular_min"] and (keliling == 0 or 4 * np.pi * area / keliling ** 2 < p["sirkular_min"]):
            continue
        kotak.append(list(cv2.boundingRect(c)))
        cv2.drawContours(akhir, [c], -1, 255, -1)
    tahap["4_mask_akhir"] = akhir

    overlay = img.copy()
    for i, (x, y, w, h) in enumerate(kotak, 1):
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, str(i), (x, max(y - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(overlay, f"Jumlah: {len(kotak)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    tahap["5_hasil"] = overlay
    return len(kotak), kotak, tahap
```

### `evaluasi.py`

```python
"""Tuning pada validasi, evaluasi akhir pada test, ablation, dan contoh gagal."""
import csv, itertools, json, time
from pathlib import Path
import cv2
import numpy as np
from pipeline import DEFAULT, proses

def iou_kotak(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    irisan = max(0, x2 - x1) * max(0, y2 - y1)
    return irisan / (a[2] * a[3] + b[2] * b[3] - irisan)

def cocokkan(pred, gt, ambang=0.5):
    pasangan = sorted(((iou_kotak(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    pakai_p, pakai_g = set(), set()
    for v, i, j in pasangan:
        if v >= ambang and i not in pakai_p and j not in pakai_g:
            pakai_p.add(i); pakai_g.add(j)
    tp = len(pakai_p)
    return tp, len(pred) - tp, len(gt) - tp

def muat(split):
    d = Path("data") / split
    gt = json.loads((d / "ground_truth.json").read_text())
    return [(n, v, cv2.imread(str(d / n)), cv2.imread(str(d / n.replace(".png", "_mask.png")), 0)) for n, v in gt.items()]

def nilai(data, **param):
    baris = []
    for nama, v, img, mask_gt in data:
        t = time.perf_counter()
        jumlah, kotak, tahap = proses(img, **param)
        ms = (time.perf_counter() - t) * 1000
        tp, fp, fn = cocokkan(kotak, v["kotak"])
        p, g = tahap["4_mask_akhir"] > 0, mask_gt > 0
        iou = (p & g).sum() / max((p | g).sum(), 1)
        baris.append(dict(nama=nama, kondisi=v["kondisi"], gt=v["jumlah"], pred=jumlah,
                          error=abs(jumlah - v["jumlah"]), tp=tp, fp=fp, fn=fn, iou=iou, ms=ms))
    return baris

def ringkas(b):
    tp, fp, fn = (sum(x[k] for x in b) for k in ("tp", "fp", "fn"))
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return dict(n=len(b), MAE=np.mean([x["error"] for x in b]), TP=tp, FP=fp, FN=fn, P=P, R=R,
                F1=2 * P * R / (P + R) if P + R else 0, IoU=np.mean([x["iou"] for x in b]),
                ms=np.mean([x["ms"] for x in b]))

def cetak(judul, r):
    print(f"{judul:28s} n={r['n']:2d} MAE={r['MAE']:.3f} TP={r['TP']} FP={r['FP']} FN={r['FN']} "
          f"P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f} IoU={r['IoU']:.3f} {r['ms']:.1f}ms")

def main():
    out = Path("hasil"); out.mkdir(exist_ok=True)
    val, test = muat("validasi"), muat("test")

    print("== 1. TUNING (hanya data validasi) ==")
    grid = []
    for s, v, k, a, r_ in itertools.product([60, 95, 130], [50, 90, 130], [3, 5, 9], [500, 900, 1500], [0.5, 0.6, 0.7]):
        r = ringkas(nilai(val, s_min=s, v_min=v, kernel=k, area_min=a, rasio_jarak=r_))
        grid.append((r["MAE"], -r["F1"], -r["IoU"], s, v, k, a, r_))
    grid.sort()
    best = dict(zip(["s_min", "v_min", "kernel", "area_min", "rasio_jarak"], grid[0][3:]))
    print("Terbaik:", best, f"MAE={grid[0][0]:.3f} F1={-grid[0][1]:.3f}")
    for nama, cfg in [("A", dict(s_min=60, v_min=50, kernel=3, area_min=500)),
                      ("B (terpilih)", best),
                      ("C", dict(s_min=130, v_min=130, kernel=9, area_min=1500))]:
        print(nama, cfg); cetak("  validasi", ringkas(nilai(val, **cfg)))
    (out / "parameter_terbaik.json").write_text(json.dumps({**DEFAULT, **best}, indent=1))

    print("\n== 2. EVALUASI AKHIR (data test) ==")
    b = nilai(test, **best)
    cetak("SEMUA", ringkas(b))
    for kondisi in sorted({x["kondisi"] for x in b}):
        cetak(kondisi, ringkas([x for x in b if x["kondisi"] == kondisi]))
    with open(out / "hasil_per_citra.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=b[0].keys()); w.writeheader(); w.writerows(b)

    print("\n== 3. ABLATION (data test) ==")
    mati = dict(blur=0, kernel=0, area_min=0, sirkular_min=0, watershed=False)
    langkah = [("HSV saja", {}), ("+ blur", dict(blur=5)), ("+ morfologi", dict(kernel=best["kernel"])),
               ("+ filter area", dict(area_min=best["area_min"])),
               ("+ filter sirkularitas", dict(sirkular_min=DEFAULT["sirkular_min"])),
               ("+ watershed (lengkap)", dict(watershed=True))]
    cfg = {**best, **mati}
    for nama, ubah in langkah:
        cfg.update(ubah); cetak(nama, ringkas(nilai(test, **cfg)))

    print("\n== 4. CONTOH BERHASIL & GAGAL ==")
    urut = sorted(b, key=lambda x: (-x["error"], -(x["fp"] + x["fn"]), x["iou"]))
    pilih = urut[:3] + [urut[-1]]
    for x in pilih:
        img = next(i for n, _, i, _ in test if n == x["nama"])
        _, _, tahap = proses(img, **best)
        d = out / x["nama"][:-4]; d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "0_input.png"), img)
        for k, g in tahap.items():
            cv2.imwrite(str(d / f"{k}.png"), g)
        print(x["nama"], "gt", x["gt"], "pred", x["pred"], "FP", x["fp"], "FN", x["fn"], f"IoU {x['iou']:.3f}")

if __name__ == "__main__":
    main()
```

### `demo.py`

```python
"""Demo:  python demo.py data/test/menempel_00.png [--tampil]"""
import argparse, json
from pathlib import Path
import cv2
from pipeline import DEFAULT, proses

ap = argparse.ArgumentParser()
ap.add_argument("citra")
ap.add_argument("--tampil", action="store_true", help="tampilkan jendela tiap tahap")
a = ap.parse_args()
img = cv2.imread(a.citra)
if img is None:
    raise SystemExit(f"Gagal membaca {a.citra}")
if img.shape[1] != 700:  # samakan lebar agar parameter area tetap berlaku
    img = cv2.resize(img, (700, round(img.shape[0] * 700 / img.shape[1])))
f = Path("hasil/parameter_terbaik.json")
param = json.loads(f.read_text()) if f.exists() else DEFAULT
jumlah, kotak, tahap = proses(img, **param)
print("Parameter:", param)
print("Jumlah buah:", jumlah)
for i, k in enumerate(kotak, 1):
    print(f"  #{i} bbox (x,y,w,h) = {k}")
d = Path("hasil/demo") / Path(a.citra).stem
d.mkdir(parents=True, exist_ok=True)
for nama, g in tahap.items():
    cv2.imwrite(str(d / f"{nama}.png"), g)
    if a.tampil:
        cv2.imshow(nama, g)
print("Tahapan disimpan di", d)
if a.tampil:
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

## 12. Sumber dan pernyataan penggunaan AI

- Materi kuliah Computer Vision Pertemuan 7 dan 8.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed.
- R. C. Gonzalez & R. E. Woods, *Digital Image Processing*.
- Dokumentasi OpenCV: https://docs.opencv.org/4.x/
- Pustaka: OpenCV, NumPy. Dataset dibuat sendiri oleh skrip (sintetis).
- **Bantuan AI:** kode, eksperimen, dan draf laporan disusun dengan bantuan Claude (AI). Bagian yang saya kerjakan atau ubah sendiri: [isi dengan jujur].
