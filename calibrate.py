#!/usr/bin/env python3
"""
calibrate.py — Mide composición real sobre galerías ya entregadas (JPEG/PNG/WebP)
y compara con las reglas actuales de app.py.

Uso:
    python calibrate.py ./galerias_entregadas
    python calibrate.py ./galerias_entregadas --min-face 0.02

Salidas:
    ./galerias_entregadas/_calibration_report.csv
    ./galerias_entregadas/_calibration_summary.json
    Resumen en consola con medianas por bucket.
"""
import sys
import os
import csv
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageOps


# ============================================================
# CASCADAS (idéntico a app.py)
# ============================================================
def _load_cascade(name):
    candidates = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(os.path.join(cv2.data.haarcascades, name))
    candidates.append(os.path.join(os.path.dirname(cv2.__file__), "data", name))
    for p in candidates:
        if os.path.exists(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty():
                return c
    return None

FACE_CASCADE_FRONTAL = _load_cascade("haarcascade_frontalface_default.xml")
FACE_CASCADE_ALT = _load_cascade("haarcascade_frontalface_alt2.xml")


# ============================================================
# DETECCIÓN MULTI-ORIENTACIÓN (idéntico a app.py)
# ============================================================
def _nms_boxes(boxes, iou_thr=0.4):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for b in boxes:
        x, y, w, h = b
        keep = True
        for k in kept:
            kx, ky, kw, kh = k
            ix1, iy1 = max(x, kx), max(y, ky)
            ix2, iy2 = min(x + w, kx + kw), min(y + h, ky + kh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = w * h + kw * kh - inter
            if union > 0 and inter / union > iou_thr:
                keep = False
                break
        if keep:
            kept.append(b)
    return kept


def detect_faces(img_rgb):
    if FACE_CASCADE_FRONTAL is None and FACE_CASCADE_ALT is None:
        return []

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h0, w0 = gray.shape
    scale = 1100.0 / max(h0, w0)
    if scale < 1.0:
        gray_s = cv2.resize(gray, (int(w0 * scale), int(h0 * scale)))
    else:
        gray_s = gray
        scale = 1.0

    sh, sw = gray_s.shape
    all_boxes_s = []
    cascades = [c for c in (FACE_CASCADE_FRONTAL, FACE_CASCADE_ALT) if c is not None]

    for angle in (0, 90, 270, 180):
        if angle == 0:
            g = gray_s
        elif angle == 90:
            g = cv2.rotate(gray_s, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 270:
            g = cv2.rotate(gray_s, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            g = cv2.rotate(gray_s, cv2.ROTATE_180)

        gh, gw = g.shape
        dets = []
        min_face = max(28, int(min(gh, gw) * 0.025))
        for casc in cascades:
            faces = casc.detectMultiScale(
                g, scaleFactor=1.08, minNeighbors=5,
                minSize=(min_face, min_face)
            )
            if len(faces):
                dets.extend(faces)

        for (x, y, fw, fh) in dets:
            if angle == 0:
                bx, by, bw, bh = x, y, fw, fh
            elif angle == 90:
                bx = y
                by = sw - (x + fw)
                bw, bh = fh, fw
            elif angle == 270:
                bx = sh - (y + fh)
                by = x
                bw, bh = fh, fw
            else:
                bx = sw - (x + fw)
                by = sh - (y + fh)
                bw, bh = fw, fh

            bx = max(0, min(bx, sw - 1))
            by = max(0, min(by, sh - 1))
            bw = max(1, min(bw, sw - bx))
            bh = max(1, min(bh, sh - by))
            all_boxes_s.append((int(bx), int(by), int(bw), int(bh)))

    all_boxes_s = _nms_boxes(all_boxes_s, iou_thr=0.35)

    inv = 1.0 / scale
    result = []
    for (x, y, w, h) in all_boxes_s:
        X, Y = int(x * inv), int(y * inv)
        W, H = int(w * inv), int(h * inv)
        if W < w0 * 0.02 or H < h0 * 0.02:
            continue
        result.append((X, Y, W, H))
    return result


# ============================================================
# FÓRMULA ACTUAL DE app.py (para comparar)
# ============================================================
def current_app_multiplier(rel_face_h):
    return float(np.interp(
        rel_face_h,
        [0.04, 0.06, 0.10, 0.15, 0.25],
        [11.2, 10.0, 8.2, 6.2, 2.5]
    ))


# ============================================================
# CARGA DE IMAGEN ENTREGADA RESPETANDO EXIF
# ============================================================
def load_image_rgb(path: Path):
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"))
    except Exception:
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            return None
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# ============================================================
# ANÁLISIS
# ============================================================
def analyze_folder(root: Path, min_face_rel=0.02):
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    rows = []

    for p in files:
        img = load_image_rgb(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        faces = detect_faces(img)

        base = {
            "file": str(p.relative_to(root)),
            "w": w,
            "h": h,
            "orientation": "V" if h > w else "H",
            "ratio": round(w / float(h), 4),
            "n_faces": len(faces),
        }

        if not faces:
            base.update({
                "face_h_rel": None,
                "implied_mult": None,
                "face_cy_norm": None,
                "face_cx_norm": None,
                "headroom_norm": None,
                "closeup": "No",
                "current_app_mult": None,
                "mult_delta": None,
            })
            rows.append(base)
            continue

        arr = np.array(faces)
        # Filtrar caras demasiado pequeñas (ruido de fondo)
        min_h = h * min_face_rel
        arr = arr[arr[:, 3] >= min_h]
        if len(arr) == 0:
            base["n_faces"] = 0
            rows.append(base)
            continue

        fx1 = int(arr[:, 0].min())
        fy1 = int(arr[:, 1].min())
        fx2 = int((arr[:, 0] + arr[:, 2]).max())
        fy2 = int((arr[:, 1] + arr[:, 3]).max())
        rep_h = float(np.median(arr[:, 3]))
        face_cx = ((fx1 + fx2) / 2.0) / w
        face_cy = ((fy1 + fy2) / 2.0) / h
        rel = rep_h / float(h)

        implied_mult = h / rep_h
        app_mult = current_app_multiplier(rel)

        base.update({
            "n_faces": int(len(arr)),
            "face_h_rel": round(rel, 4),
            "implied_mult": round(implied_mult, 2),
            "face_cy_norm": round(face_cy, 3),
            "face_cx_norm": round(face_cx, 3),
            "headroom_norm": round(fy1 / h, 3),
            "closeup": "Sí" if rel > 0.22 else "No",
            "current_app_mult": round(app_mult, 2),
            "mult_delta": round(implied_mult - app_mult, 2),
        })
        rows.append(base)

    return rows


def bucket_name(rel):
    if rel < 0.08:
        return "pequeño <8%"
    if rel < 0.18:
        return "medio 8-18%"
    if rel < 0.28:
        return "grande 18-28%"
    return "muy grande >28%"


def summarize(rows):
    with_faces = [r for r in rows if r.get("n_faces", 0) > 0]
    print(f"\nTotal imágenes: {len(rows)} | con rostro útil: {len(with_faces)}")

    ratios = defaultdict(int)
    for r in rows:
        ratios[round(r["ratio"], 2)] += 1
    print("\nDistribución de ratios (top 10):")
    for k, v in sorted(ratios.items(), key=lambda x: -x[1])[:10]:
        print(f"  {k:>6}: {v}")

    if not with_faces:
        return {}

    summary = {"total": len(rows), "with_faces": len(with_faces), "buckets": {}, "by_n_faces": {}}

    # Buckets por tamaño de rostro + orientación
    buckets = defaultdict(list)
    for r in with_faces:
        buckets[(bucket_name(r["face_h_rel"]), r["orientation"])].append(r)

    print("\nPor tamaño relativo del rostro y orientación:")
    for (b, orient), items in sorted(buckets.items()):
        mult = float(np.median([i["implied_mult"] for i in items]))
        cy = float(np.median([i["face_cy_norm"] for i in items]))
        cx = float(np.median([i["face_cx_norm"] for i in items]))
        hr = float(np.median([i["headroom_norm"] for i in items]))
        rel = float(np.median([i["face_h_rel"] for i in items]))
        delta = float(np.median([i["mult_delta"] for i in items]))
        print(f"  {b:<16} {orient} (n={len(items):>3}): "
              f"rel={rel:.3f} | mult_real={mult:5.2f} | "
              f"app={current_app_multiplier(rel):5.2f} (Δ={delta:+5.2f}) | "
              f"cy={cy:.2f} | cx={cx:.2f} | headroom={hr:.2f}")
        summary["buckets"][f"{b}_{orient}"] = {
            "n": len(items),
            "rel_face_h_median": round(rel, 4),
            "mult_real_median": round(mult, 2),
            "app_mult_at_median": round(current_app_multiplier(rel), 2),
            "delta_median": round(delta, 2),
            "face_cy_norm_median": round(cy, 3),
            "face_cx_norm_median": round(cx, 3),
            "headroom_norm_median": round(hr, 3),
        }

    # Por número de rostros (grupos, propuesta, pareja)
    by_n = defaultdict(list)
    for r in with_faces:
        by_n[min(r["n_faces"], 4)].append(r)
    print("\nPor número de rostros:")
    for n, items in sorted(by_n.items()):
        mult = float(np.median([i["implied_mult"] for i in items]))
        cy = float(np.median([i["face_cy_norm"] for i in items]))
        print(f"  n={n} (n_img={len(items):>3}): mult_real={mult:5.2f} | cy={cy:.2f}")
        summary["by_n_faces"][str(n)] = {
            "n_images": len(items),
            "mult_real_median": round(mult, 2),
            "face_cy_norm_median": round(cy, 3),
        }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Calibra reglas de recorte sobre entregas finales.")
    parser.add_argument("folder", nargs="?", default=".", help="Carpeta con JPEGs entregados")
    parser.add_argument("--min-face", type=float, default=0.02, help="Altura mínima relativa de rostro")
    args = parser.parse_args()

    root = Path(args.folder).expanduser().resolve()
    if not root.exists():
        print(f"❌ No existe: {root}")
        sys.exit(1)

    print(f"Analizando: {root}")
    rows = analyze_folder(root, min_face_rel=args.min_face)
    if not rows:
        print("No se encontraron imágenes compatibles.")
        sys.exit(0)

    # CSV
    csv_path = root / "_calibration_report.csv"
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n📄 CSV: {csv_path}")

    summary = summarize(rows)

    json_path = root / "_calibration_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📄 JSON: {json_path}")

    print("""
Siguiente paso:
  1) Envíame el resumen de arriba (o el _calibration_summary.json).
  2) Ajusto auto_multiplier_for_face() y vertical_position en app.py con tus medianas reales.
""")


if __name__ == "__main__":
    main()
