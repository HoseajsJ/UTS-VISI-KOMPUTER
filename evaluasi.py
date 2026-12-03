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
