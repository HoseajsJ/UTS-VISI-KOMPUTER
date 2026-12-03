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