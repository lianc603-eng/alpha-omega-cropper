import streamlit as st
import rawpy
import cv2
import numpy as np
from pathlib import Path
import math
import os
import io
import zipfile
import csv
import tempfile
from collections import defaultdict


# ============================================================
# CONFIGURACIÓN DE PÁGINA
# ============================================================
st.set_page_config(
    page_title="Alpha & Omega | RAW Sidecar Darktable",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .stApp { background-color: #FAF9F6; color: #1A1A1A; }
        .stButton>button {
            background-color: #1A1A1A;
            color: #FAF9F6;
            border-radius: 2px;
            border: none;
            padding: 0.5rem 1.2rem;
            font-weight: 500;
            letter-spacing: 0.05em;
        }
        .stButton>button:hover { background-color: #333333; color: #FFFFFF; }
        h1, h2, h3 { font-family: 'Georgia', serif; font-weight: 400; color: #111111; }
    </style>
""", unsafe_allow_html=True)


# ============================================================
# CASCADAS DE ROSTROS (con respaldo)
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
# CARGA DE RAW CON FALLBACK A JPEG INCORPORADO
# ============================================================
def _jpeg_end_from_soi(data: bytes, start: int) -> int:
    """Devuelve el índice final (exclusivo) del JPEG que empieza en `start` (FF D8), o -1."""
    n = len(data)
    pos = start + 2
    while pos + 1 < n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos + 1 < n and data[pos + 1] == 0xFF:
            pos += 1
        if pos + 1 >= n:
            break
        marker = data[pos + 1]
        if marker == 0xD9:  # EOI
            return pos + 2
        if marker == 0xDA:  # SOS: empieza entropía, buscar EOI
            eoi = data.find(b"\xff\xd9", pos + 2)
            return eoi + 2 if eoi != -1 else -1
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            pos += 2
            continue
        if marker in (0xD8, 0x00):
            pos += 2
            continue
        if pos + 3 < n:
            seg_len = int.from_bytes(data[pos + 2:pos + 4], "big")
            if seg_len < 2:
                pos += 2
            else:
                pos += 2 + seg_len
        else:
            break
    return -1


def extract_embedded_preview_rgb(data: bytes):
    """Busca el JPEG embebido más grande dentro del RAW y lo devuelve en RGB."""
    best_rgb = None
    best_area = 0
    pos = 0
    n = len(data)
    seen = 0

    while pos < n:
        start = data.find(b"\xff\xd8\xff", pos)
        if start == -1:
            break
        end = _jpeg_end_from_soi(data, start)
        if end == -1:
            pos = start + 3
            continue
        jpeg_bytes = data[start:end]
        pos = end
        seen += 1
        if seen > 20:
            break

        try:
            from PIL import Image, ImageOps
            im = Image.open(io.BytesIO(jpeg_bytes))
            im = ImageOps.exif_transpose(im)
            w, h = im.size
            if w * h > best_area:
                best_rgb = np.array(im.convert("RGB"))
                best_area = w * h
        except Exception:
            try:
                arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    h, w = img_bgr.shape[:2]
                    if w * h > best_area:
                        best_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                        best_area = w * h
            except Exception:
                pass

    return best_rgb


def load_raw_from_bytes_detailed(data: bytes):
    """
    Devuelve (rgb, fuente).
    Orden:
      1) JPEG incrustado en el RAW (rápido, no depende de LibRaw).
      2) rawpy desde BytesIO.
      3) rawpy desde archivo temporal .arw.
      4) JPEG incrustado aunque sea pequeño.
    """
    preview = extract_embedded_preview_rgb(data)
    if preview is not None:
        h, w = preview.shape[:2]
        if min(w, h) >= 400:
            return preview, "jpeg_embebido"

    try:
        with rawpy.imread(io.BytesIO(data)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True, half_size=True,
                no_auto_bright=False, output_bps=8
            )
        return rgb, "rawpy_buffer"
    except Exception:
        pass

    tmp_path = None
    last_err = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".arw") as tf:
            tf.write(data)
            tmp_path = tf.name
        with rawpy.imread(tmp_path) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True, half_size=True,
                no_auto_bright=False, output_bps=8
            )
        return rgb, "rawpy_tempfile"
    except Exception as e:
        last_err = e
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if preview is not None:
        return preview, "jpeg_embebido_pequeno"

    raise ValueError(
        f"No se pudo leer el RAW. rawpy falló ({last_err}) y no se encontró JPEG incrustado."
    )


def load_raw_from_bytes(data):
    img, _ = load_raw_from_bytes_detailed(data)
    return img


def load_raw_preview_detailed(file_path):
    data = Path(file_path).read_bytes()
    return load_raw_from_bytes_detailed(data)


def load_raw_preview(file_path):
    img, _ = load_raw_preview_detailed(file_path)
    return img


# ============================================================
# DETECCIÓN DE ROSTROS MULTI-ORIENTACIÓN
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
    """
    Detecta rostros en 0°, 90°, 180°, 270° para capturar:
      - parejas normales (0°)
      - bebés acostados de lado (90°/270°)
      - fotos invertidas (180°)
    Devuelve cajas (x, y, w, h) en píxeles de la imagen original.
    """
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


def analyze_couple(img_rgb):
    faces = detect_faces(img_rgb)
    if not faces:
        return {
            "has_faces": False, "count": 0, "bbox_px": None,
            "faces": [], "synthetic": False, "rep_face_h": None
        }
    arr = np.array(faces)
    x1 = int(arr[:, 0].min())
    y1 = int(arr[:, 1].min())
    x2 = int((arr[:, 0] + arr[:, 2]).max())
    y2 = int((arr[:, 1] + arr[:, 3]).max())
    rep_face_h = float(np.median(arr[:, 3]))
    return {
        "has_faces": True,
        "count": len(faces),
        "bbox_px": (x1, y1, x2, y2),
        "faces": faces,
        "synthetic": False,
        "rep_face_h": rep_face_h
    }


def build_synthetic_couple(w, h, cx_norm, cy_norm):
    cx, cy = cx_norm * w, cy_norm * h
    face_h = min(w, h) * 0.12
    face_w = face_h * 0.75
    return {
        "has_faces": True, "count": 1,
        "bbox_px": (int(cx - face_w / 2), int(cy - face_h / 2),
                    int(cx + face_w / 2), int(cy + face_h / 2)),
        "faces": [], "synthetic": True, "rep_face_h": face_h
    }


# ============================================================
# DETECCIÓN DE HORIZONTE CON CONFIANZA (CORREGIDA)
# ============================================================
def detect_horizon_angle(img_rgb, max_angle=7.0, min_confidence=0.42,
                         is_closeup=False):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 1200.0 / max(h, w)
    gray_s = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
    sh, sw = gray_s.shape

    gray_b = cv2.GaussianBlur(gray_s, (5, 5), 0)
    edges = cv2.Canny(gray_b, 60, 180, apertureSize=3)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    min_len = int(min(sh, sw) * 0.15)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=85,
        minLineLength=min_len, maxLineGap=15
    )
    if lines is None:
        return 0.0, 0.0

    votes = []
    vertical_votes = 0.0
    horizontal_votes = 0.0

    # CORRECCIÓN: aplanar las líneas a forma (N, 4) para compatibilidad
    # con OpenCV 4.x/5.x y evitar TypeError al desempaquetar.
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))

        if abs(angle) <= max_angle:
            votes.append((angle, length))
            horizontal_votes += length
        elif abs(angle - 90) <= max_angle:
            votes.append((angle - 90, length * 0.75))
            vertical_votes += length
        elif abs(angle + 90) <= max_angle:
            votes.append((angle + 90, length * 0.75))
            vertical_votes += length

    if len(votes) < 4:
        return 0.0, 0.0

    bins = defaultdict(float)
    for tilt, wt in votes:
        bins[round(tilt)] += wt

    best_key = max(bins, key=bins.get)
    cluster = [(t, wt) for (t, wt) in votes if abs(t - best_key) <= 1.0]
    total_w = sum(wt for _, wt in cluster)
    if total_w <= 0:
        return 0.0, 0.0

    angle = sum(t * wt for t, wt in cluster) / total_w
    total_support = sum(bins.values())
    confidence = total_w / total_support if total_support > 0 else 0.0

    if vertical_votes > horizontal_votes * 3.0 and horizontal_votes < sw * 0.5:
        confidence *= 0.8

    vote_factor = min(1.0, len(votes) / 6.0)
    confidence *= vote_factor

    if abs(angle) < 0.3:
        return 0.0, confidence

    effective_min = min_confidence + (0.12 if is_closeup else 0.0)
    if confidence < effective_min:
        return 0.0, confidence

    return float(angle), float(confidence)


# ============================================================
# GEOMETRÍA DEL RECORTE
# ============================================================
def _safe_area(w, h, angle_deg):
    rad = math.radians(abs(angle_deg))
    sin_a, cos_a = abs(math.sin(rad)), abs(math.cos(rad))
    if abs(angle_deg) < 0.15:
        return float(w), float(h)
    safe_w = w * cos_a - h * sin_a
    safe_h = h * cos_a - w * sin_a
    if safe_w <= w * 0.5 or safe_h <= h * 0.5:
        scale = 1.0 / (cos_a + sin_a * max(w / h, h / w))
        safe_w, safe_h = w * scale, h * scale
    return safe_w, safe_h


def compute_centered_crop(w, h, angle_deg, target_ratio, cx_norm=0.5, cy_norm=0.5):
    safe_w, safe_h = _safe_area(w, h, angle_deg)
    min_left = (w - safe_w) / 2.0
    min_top = (h - safe_h) / 2.0

    if target_ratio is None:
        return min_top / h, min_left / w, (min_top + safe_h) / h, (min_left + safe_w) / w

    safe_aspect = safe_w / safe_h
    if safe_aspect > target_ratio:
        crop_h = safe_h
        crop_w = crop_h * target_ratio
    else:
        crop_w = safe_w
        crop_h = crop_w / target_ratio

    left = cx_norm * w - crop_w / 2.0
    top = cy_norm * h - crop_h / 2.0
    left = max(min_left, min(left, w - min_left - crop_w))
    top = max(min_top, min(top, h - min_top - crop_h))

    return (top / h, left / w, (top + crop_h) / h, (left + crop_w) / w)


def auto_multiplier_for_face(rep_face_h, h):
    rel = rep_face_h / float(h)
    mult = 8.2 - 26.0 * rel
    return float(np.clip(mult, 2.35, 7.2))


def compute_smart_crop(w, h, angle_deg, target_ratio, couple,
                       tightness=1.0, vertical_position=0.30):
    safe_w, safe_h = _safe_area(w, h, angle_deg)
    margin_x = (w - safe_w) / 2.0
    margin_y = (h - safe_h) / 2.0

    if target_ratio is None:
        return (margin_y / h, margin_x / w,
                (margin_y + safe_h) / h, (margin_x + safe_w) / w)

    if not couple["has_faces"]:
        return compute_centered_crop(w, h, angle_deg, target_ratio, 0.5, 0.5)

    fx1, fy1, fx2, fy2 = couple["bbox_px"]
    face_w = max(1, fx2 - fx1)
    face_h = max(1, fy2 - fy1)
    face_cx = (fx1 + fx2) / 2.0
    face_cy = (fy1 + fy2) / 2.0

    rep_h = couple.get("rep_face_h") or float(face_h)
    auto_mult = auto_multiplier_for_face(rep_h, h)
    mult = auto_mult / max(tightness, 0.4)

    ratio_used = target_ratio

    crop_h = rep_h * mult
    crop_w = crop_h * ratio_used

    min_crop_w = face_w * 1.8
    if crop_w < min_crop_w:
        crop_w = min_crop_w
        crop_h = crop_w / ratio_used

    min_crop_h = rep_h * 2.2
    if crop_h < min_crop_h:
        crop_h = min_crop_h
        crop_w = crop_h * ratio_used

    if crop_w > safe_w:
        crop_w = safe_w
        crop_h = crop_w / ratio_used
    if crop_h > safe_h:
        crop_h = safe_h
        crop_w = crop_h * ratio_used

    crop_top = face_cy - vertical_position * crop_h
    crop_left = face_cx - crop_w / 2.0

    max_top = h - margin_y - crop_h
    max_left = w - margin_x - crop_w
    crop_top = max(margin_y, min(crop_top, max_top))
    crop_left = max(margin_x, min(crop_left, max_left))

    return (crop_top / h, crop_left / w,
            (crop_top + crop_h) / h, (crop_left + crop_w) / w)


# ============================================================
# XMP
# ============================================================
def build_xmp_content(rotation_ccw, top, left, bottom, right, raw_filename):
    dt_angle = -rotation_ccw
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Rating="0"
    xmpMM:DerivedFrom="{raw_filename}"
    darktable:xmp_version="5"
    darktable:raw_params="0"
    crs:HasCrop="True"
    crs:CropTop="{top:.6f}"
    crs:CropLeft="{left:.6f}"
    crs:CropBottom="{bottom:.6f}"
    crs:CropRight="{right:.6f}"
    crs:CropAngle="{dt_angle:.4f}"
    crs:CropConstrainToWarp="1"
    crs:HasSettings="True">
   <darktable:history/>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def write_darktable_xmp(raw_path, rotation_ccw, top, left, bottom, right):
    xmp_path = raw_path.parent / f"{raw_path.name}.xmp"
    xmp_path.write_text(
        build_xmp_content(rotation_ccw, top, left, bottom, right, raw_path.name),
        encoding="utf-8"
    )
    return xmp_path


# ============================================================
# PREVISUALIZACIÓN
# ============================================================
def draw_annotations(img_rgb, couple, crop_box, focus_point):
    img = img_rgb.copy()
    h, w = img.shape[:2]
    thick_big = max(2, int(min(w, h) / 200))
    thick_small = max(2, int(min(w, h) / 260))
    top, left, bottom, right = crop_box

    cv2.rectangle(img, (int(left * w), int(top * h)),
                  (int(right * w), int(bottom * h)), (255, 255, 0), thick_big)

    if couple["has_faces"]:
        if not couple.get("synthetic", False):
            for (fx, fy, fw, fh) in couple["faces"]:
                cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), thick_small)
        fx1, fy1, fx2, fy2 = couple["bbox_px"]
        cv2.rectangle(img, (fx1, fy1), (fx2, fy2), (0, 200, 255), thick_big)

    cx, cy = focus_point
    cv2.drawMarker(img, (int(cx * w), int(cy * h)), (255, 0, 0),
                   cv2.MARKER_CROSS, max(20, int(min(w, h) / 40)),
                   max(2, int(min(w, h) / 300)))
    return img


def preview_rotated_crop(img_rgb, rotation_ccw, top, left, bottom, right):
    h, w = img_rgb.shape[:2]
    if abs(rotation_ccw) > 0.01:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rotation_ccw, 1.0)
        rotated = cv2.warpAffine(img_rgb, M, (w, h), borderValue=(20, 20, 20))
    else:
        rotated = img_rgb
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    return rotated[y1:y2, x1:x2]


def downscale(img, max_dim=1400):
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def resolve_ratio(option, w, h):
    if option == "Sin recorte (solo enderezar)":
        return None
    if option == "Original (mantener proporción)":
        return w / float(h)
    if option == "Auto (3:2 horiz / 2:3 vert)":
        return (3 / 2) if w >= h else (2 / 3)
    mapping = {
        "3:2 (Horizontal Clásico)": 3 / 2,
        "2:3 (Retrato Clásico)": 2 / 3,
        "4:5 (Instagram Vertical)": 4 / 5,
        "16:9 (Cine / Pantalla)": 16 / 9,
        "1:1 (Cuadrado)": 1.0,
    }
    return mapping.get(option)


# ============================================================
# CACHÉ DEL ANÁLISIS DE LA REFERENCIA
# ============================================================
@st.cache_data(show_spinner=False, max_entries=6)
def analyze_reference_cached(data_bytes, max_angle, min_confidence,
                              enable_straighten, enable_face_center):
    img, source = load_raw_from_bytes_detailed(data_bytes)
    h, w = img.shape[:2]

    if enable_face_center:
        couple = analyze_couple(img)
    else:
        couple = {"has_faces": False, "count": 0, "bbox_px": None,
                  "faces": [], "synthetic": False, "rep_face_h": None}

    rep_h = couple.get("rep_face_h") or 0
    is_closeup = bool(rep_h and (rep_h / float(h)) > 0.22)

    if enable_straighten:
        horizon, conf = detect_horizon_angle(
            img, max_angle=max_angle, min_confidence=min_confidence,
            is_closeup=is_closeup
        )
    else:
        horizon, conf = 0.0, 0.0

    return img, couple, horizon, conf, is_closeup, source


# ============================================================
# INTERFAZ — SIDEBAR
# ============================================================
st.title("Alpha & Omega — Enderezado y Recorte 100% RAW para Darktable")
st.caption("Genera archivos sidecar (.ARW.xmp) sin alterar tus originales. Calibrado con 16 referencias.")

with st.sidebar:
    st.header("Configuración")

    st.divider()
    st.subheader("1. Enderezado")
    enable_straighten = st.checkbox("Enderezar horizonte automáticamente", value=True)
    max_angle = st.slider("Ángulo máximo permitido (°)", 1.0, 15.0, 7.0, 0.5)
    min_confidence = st.slider(
        "Confianza mínima para rotar",
        0.20, 0.80, 0.42, 0.02,
        help="Si el horizonte no es claro (sábanas, ramas, close-ups), la foto NO se rota."
    )

    st.divider()
    st.subheader("2. Recorte")
    aspect_option = st.selectbox(
        "Proporción de recorte",
        [
            "Auto (3:2 horiz / 2:3 vert)",
            "Original (mantener proporción)",
            "3:2 (Horizontal Clásico)",
            "2:3 (Retrato Clásico)",
            "4:5 (Instagram Vertical)",
            "16:9 (Cine / Pantalla)",
            "1:1 (Cuadrado)",
            "Sin recorte (solo enderezar)"
        ]
    )
    enable_face_center = st.checkbox("Detectar rostros automáticamente", value=True)

    st.divider()
    st.subheader("3. Estilo de encuadre")
    tightness = st.slider(
        "Ajuste de encuadre",
        0.7, 1.5, 1.0, 0.05,
        help="0.7 = más suelto (más contexto)\n"
             "1.0 = medio (recomendado)\n"
             "1.5 = más apretado"
    )
    vertical_position = st.slider(
        "Posición vertical de los rostros",
        0.15, 0.45, 0.30, 0.01,
        help="0.30 = rostros en tercio superior con headroom para sombreros/tocados."
    )
    st.caption(
        "📐 Reglas calibradas: rostros en tercio superior (~30%), "
        "multiplicador adaptativo según escala del rostro, "
        "detección multi-orientación para bebés acostados de lado."
    )

    st.divider()
    overwrite_xmp = st.checkbox("Sobrescribir si ya existe un .ARW.xmp", value=True)


# ============================================================
# SELECTOR DE ORIGEN
# ============================================================
source_mode = st.radio(
    "¿De dónde tomamos las fotos?",
    ["📁 Carpeta local", "⬆️ Subir archivos"],
    horizontal=True
)


# ============================================================
# FLUJO 1: CARPETA LOCAL
# ============================================================
if source_mode == "📁 Carpeta local":
    st.caption(
        "Modo rápido: procesa todos los RAW con detección automática por foto. "
        "Para vista previa y ajustes manuales usa **⬆️ Subir archivos**."
    )
    input_dir = st.text_input("Carpeta de tus RAW", value="./fotos_raw")
    valid_exts = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf"}
    in_path = Path(input_dir)
    raw_files = sorted(
        [f for f in in_path.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]
    ) if in_path.exists() else []

    if not in_path.exists():
        st.warning(f"La carpeta `{input_dir}` no existe.")
        st.stop()
    if not raw_files:
        st.info(f"No se encontraron RAW en `{input_dir}`.")
        st.stop()

    st.info(f"Se encontraron **{len(raw_files)} archivos RAW** en `{input_dir}`.")

    if st.button("GENERAR .ARW.XMP", use_container_width=True, type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_area = st.container()
        processed = 0
        report_rows = []

        for idx, file_path in enumerate(raw_files):
            status_text.text(f"Analizando ({idx + 1}/{len(raw_files)}): {file_path.name}...")
            xmp_target = file_path.parent / f"{file_path.name}.xmp"

            if xmp_target.exists() and not overwrite_xmp:
                progress_bar.progress((idx + 1) / len(raw_files))
                continue

            try:
                img, source = load_raw_preview_detailed(file_path)
                h, w = img.shape[:2]

                if enable_face_center:
                    couple = analyze_couple(img)
                else:
                    couple = {"has_faces": False, "count": 0, "bbox_px": None,
                              "faces": [], "synthetic": False, "rep_face_h": None}

                rep_h = couple.get("rep_face_h") or 0
                is_closeup = bool(rep_h and (rep_h / float(h)) > 0.22)

                if enable_straighten:
                    angle, confidence = detect_horizon_angle(
                        img, max_angle=max_angle,
                        min_confidence=min_confidence,
                        is_closeup=is_closeup
                    )
                else:
                    angle, confidence = 0.0, 0.0

                target_ratio = resolve_ratio(aspect_option, w, h)
                top, left, bottom, right = compute_smart_crop(
                    w, h, angle, target_ratio, couple,
                    tightness=tightness, vertical_position=vertical_position
                )

                write_darktable_xmp(file_path, angle, top, left, bottom, right)
                processed += 1

                auto_mult = (auto_multiplier_for_face(rep_h, h)
                             if (rep_h and target_ratio is not None) else None)

                report_rows.append({
                    "archivo": file_path.name,
                    "fuente": source,
                    "angulo": f"{angle:+.2f}",
                    "confianza": f"{confidence:.2f}",
                    "rotado": "Sí" if abs(angle) >= 0.3 else "No",
                    "rostros": couple["count"],
                    "closeup": "Sí" if is_closeup else "No",
                    "mult": f"{auto_mult:.2f}" if auto_mult else "-",
                })

                if idx < 15:
                    with log_area:
                        st.write(
                            f"**{file_path.name}** | Fuente: `{source}` | "
                            f"Ángulo: `{angle:+.2f}°` (conf. `{confidence:.2f}`) | "
                            f"Rostros: `{couple['count']}`"
                        )
            except Exception as e:
                st.error(f"Error con {file_path.name}: {e}")

            progress_bar.progress((idx + 1) / len(raw_files))

        if report_rows:
            report_path = in_path / "_alpha_omega_report.csv"
            with open(report_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
                writer.writeheader()
                writer.writerows(report_rows)
            st.caption(f"📄 Reporte guardado en `{report_path}`")

        status_text.success(f"✅ Listo. Se generaron {processed} archivos .ARW.xmp.")


# ============================================================
# FLUJO 2: SUBIR ARCHIVOS + REFERENCIA
# ============================================================
else:
    uploaded = st.file_uploader(
        "Sube tus archivos RAW",
        type=["arw", "cr2", "cr3", "nef", "dng", "raf"],
        accept_multiple_files=True
    )

    if not uploaded:
        st.info("""
        **¿Cómo funciona?**
        1. Sube tus RAW.
        2. Elige una **foto de referencia** para ver exactamente el recorte y enderezado.
        3. Ajusta si lo necesitas (ángulo manual, punto de enfoque manual).
        4. Genera y descarga un ZIP con los `.ARW.xmp`.
        """)
        st.stop()

    st.success(f"**{len(uploaded)} archivos** cargados.")

    # --- Selección de referencia ---
    st.markdown("### 📸 1. Elige una foto de referencia")
    ref_names = [f.name for f in uploaded]
    ref_name = st.selectbox("Foto de referencia", ref_names, index=0, label_visibility="collapsed")
    ref_file = next(f for f in uploaded if f.name == ref_name)
    ref_bytes = ref_file.getvalue()

    with st.spinner(f"Analizando {ref_name}..."):
        (ref_img, couple_auto, auto_horizon, auto_conf,
         is_closeup_auto, ref_source) = analyze_reference_cached(
            ref_bytes, max_angle, min_confidence,
            enable_straighten, enable_face_center
        )
        h, w = ref_img.shape[:2]

        if couple_auto["has_faces"]:
            fx1, fy1, fx2, fy2 = couple_auto["bbox_px"]
            auto_cx = ((fx1 + fx2) / 2.0) / w
            auto_cy = ((fy1 + fy2) / 2.0) / h
        else:
            auto_cx, auto_cy = 0.5, 0.5

    if ref_source.startswith("jpeg_embebido"):
        st.caption(
            f"ℹ️ Análisis hecho con la vista previa JPEG incrustada (`{ref_source}`). "
            "Darktable sí abrirá el RAW completo con normalidad."
        )

    # --- Ajustes manuales ---
    st.markdown("### 🎛️ 2. Ajusta si lo necesitas")
    col_angle, col_focus = st.columns(2)

    with col_angle:
        st.markdown("**Ángulo de rotación**")
        use_manual_angle = st.checkbox("Forzar ángulo manual", value=False, key="manual_angle")
        if use_manual_angle:
            rotation_ccw = st.slider(
                "Rotación (°)", -max_angle, max_angle,
                float(auto_horizon), 0.1
            )
            st.caption("→ Se aplicará a TODAS las fotos.")
        else:
            rotation_ccw = auto_horizon
            st.metric("Rotación automática", f"{rotation_ccw:+.2f}°")
            st.caption(f"Confianza del horizonte: {auto_conf:.2f}")

    with col_focus:
        st.markdown("**Punto de enfoque**")
        use_manual_focus = st.checkbox("Forzar enfoque manual", value=False, key="manual_focus")
        if use_manual_focus:
            cx = st.slider("Enfoque X", 0.0, 1.0, float(auto_cx), 0.01)
            cy = st.slider("Enfoque Y", 0.0, 1.0, float(auto_cy), 0.01)
            st.caption(f"→ Punto ({cx:.2f}, {cy:.2f}) fijo para TODAS.")
        else:
            cx, cy = auto_cx, auto_cy
            st.metric("Enfoque automático", f"({cx:.2f}, {cy:.2f})")
            if couple_auto["has_faces"]:
                st.caption(f"✓ {couple_auto['count']} rostro(s) detectado(s)")
            else:
                st.caption("⚠️ Sin rostro → centro")

    # --- Preview ---
    st.markdown("### 👁️ 3. Vista previa")
    couple_preview = build_synthetic_couple(w, h, cx, cy) if use_manual_focus else couple_auto
    target_ratio = resolve_ratio(aspect_option, w, h)

    top, left, bottom, right = compute_smart_crop(
        w, h, rotation_ccw, target_ratio, couple_preview,
        tightness=tightness, vertical_position=vertical_position
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Original + zona de recorte**")
        annotated = draw_annotations(ref_img, couple_preview, (top, left, bottom, right), (cx, cy))
        st.image(downscale(annotated), use_container_width=True)
    with col_r:
        st.markdown("**Resultado tras rotar y recortar**")
        cropped = preview_rotated_crop(ref_img, rotation_ccw, top, left, bottom, right)
        st.image(downscale(cropped), use_container_width=True)

    # --- Diagnóstico ---
    with st.expander("🔬 Diagnóstico de la referencia"):
        rep_h = couple_preview.get("rep_face_h") or 0
        auto_mult = (auto_multiplier_for_face(rep_h, h)
                     if (rep_h and target_ratio is not None) else None)
        st.json({
            "fuente_analisis": ref_source,
            "rostros_detectados": couple_preview["count"],
            "manual_sintetico": couple_preview.get("synthetic", False),
            "altura_rostro_px": round(rep_h, 1),
            "altura_relativa": f"{(rep_h / h * 100):.1f}%" if rep_h else "N/A",
            "closeup": bool(rep_h and rep_h / h > 0.22),
            "multiplicador_auto": round(auto_mult, 2) if auto_mult else None,
            "angulo_auto": round(auto_horizon, 2),
            "confianza_horizonte": round(auto_conf, 2),
        })

    # --- Procesar lote ---
    st.markdown("### 🚀 4. Aplicar a todas las fotos")
    if st.button(f"GENERAR {len(uploaded)} XMPs", use_container_width=True, type="primary"):
        progress = st.progress(0)
        status = st.empty()
        zip_buffer = io.BytesIO()
        errors = []
        processed = 0
        report_rows = []

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, ufile in enumerate(uploaded):
                status.text(f"Procesando ({idx + 1}/{len(uploaded)}): {ufile.name}")
                try:
                    img, source = load_raw_from_bytes_detailed(ufile.getvalue())
                    ih, iw = img.shape[:2]

                    if use_manual_focus:
                        couple = build_synthetic_couple(iw, ih, cx, cy)
                    elif enable_face_center:
                        couple = analyze_couple(img)
                    else:
                        couple = {"has_faces": False, "count": 0, "bbox_px": None,
                                  "faces": [], "synthetic": False, "rep_face_h": None}

                    rep_h = couple.get("rep_face_h") or 0
                    is_closeup = bool(rep_h and (rep_h / float(ih)) > 0.22)

                    if use_manual_angle:
                        photo_angle = rotation_ccw
                    elif enable_straighten:
                        photo_angle, _ = detect_horizon_angle(
                            img, max_angle=max_angle,
                            min_confidence=min_confidence,
                            is_closeup=is_closeup
                        )
                    else:
                        photo_angle = 0.0

                    photo_ratio = resolve_ratio(aspect_option, iw, ih)
                    t, l, b, r = compute_smart_crop(
                        iw, ih, photo_angle, photo_ratio, couple,
                        tightness=tightness, vertical_position=vertical_position
                    )

                    xmp = build_xmp_content(photo_angle, t, l, b, r, ufile.name)
                    zf.writestr(f"{ufile.name}.xmp", xmp)
                    processed += 1

                    report_rows.append({
                        "archivo": ufile.name,
                        "fuente": source,
                        "angulo": f"{photo_angle:+.2f}",
                        "rotado": "Sí" if abs(photo_angle) >= 0.3 else "No",
                        "rostros": couple["count"],
                        "closeup": "Sí" if is_closeup else "No",
                    })
                except Exception as e:
                    errors.append(f"{ufile.name}: {e}")

                progress.progress((idx + 1) / len(uploaded))

        status.empty()
        progress.empty()

        if errors:
            st.warning("⚠️ Algunos archivos fallaron:")
            for err in errors:
                st.write(f"- {err}")

        st.success(f"✅ Listo. {processed} XMPs generados.")
        if report_rows:
            st.markdown("### 📄 Reporte")
            st.dataframe(report_rows, use_container_width=True)

        zip_buffer.seek(0)
        st.download_button(
            "⬇️ Descargar ZIP con los XMPs",
            zip_buffer.getvalue(),
            file_name="alpha_omega_xmps.zip",
            mime="application/zip",
            use_container_width=True
        )
