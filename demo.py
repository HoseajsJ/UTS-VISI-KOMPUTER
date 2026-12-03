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