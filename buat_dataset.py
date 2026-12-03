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