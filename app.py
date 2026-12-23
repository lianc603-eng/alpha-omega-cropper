import streamlit as st
import rawpy
import cv2
import numpy as np
from pathlib import Path
import math
import os

# --- CONFIGURACIÓN DE PÁGINA ---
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

# Carga segura del clasificador de rostros (compatible con Streamlit Cloud / headless)
if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
    _cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
else:
    _cascade_path = os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_default.xml")

FACE_CASCADE = cv2.CascadeClassifier(_cascade_path) if os.path.exists(_cascade_path) else None

# --- FUNCIONES DE ANÁLISIS ---

def load_raw_preview(file_path):
    with rawpy.imread(str(file_path)) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            half_size=True,
            no_auto_bright=False,
            output_bps=8
        )
    return rgb

def detect_horizon_angle(img_rgb, max_angle=7.0):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 1000.0 / max(h, w)
    gray_small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray

    edges = cv2.Canny(gray_small, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=100,
        minLineLength=int(min(gray_small.shape) * 0.15),
        maxLineGap=20
    )

    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(angle) <= max_angle:
            angles.append(angle)
        elif abs(angle - 90) <= max_angle:
            angles.append(angle - 90)
        elif abs(angle + 90) <= max_angle:
            angles.append(angle + 90)

    if not angles:
        return 0.0

    return float(np.median(angles))

def detect_subject_center_norm(img_rgb):
    if FACE_CASCADE is None or FACE_CASCADE.empty():
        return 0.5, 0.5, False

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = 1000.0 / max(h, w)
    gray_small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray

    faces = FACE_CASCADE.detectMultiScale(gray_small, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    if len(faces) == 0:
        return 0.5, 0.5, False

    total_area = 0
    cx_sum, cy_sum = 0.0, 0.0
    for (x, y, fw, fh) in faces:
        area = fw * fh
        cx_sum += (x + fw / 2.0) * area
        cy_sum += (y + fh / 2.0) * area
        total_area += area

    inv_scale = (1.0 / scale) if scale < 1.0 else 1.0
    cx = ((cx_sum / total_area) * inv_scale) / w
    cy = ((cy_sum / total_area) * inv_scale) / h
    return cx, cy, True

def compute_xmp_crop_bounds(w, h, angle_deg, target_ratio, cx_norm, cy_norm):
    rad = math.radians(abs(angle_deg))
    sin_a, cos_a = abs(math.sin(rad)), abs(math.cos(rad))

    if abs(angle_deg) < 0.15:
        safe_w, safe_h = float(w), float(h)
    else:
        safe_w = w * cos_a - h * sin_a
        safe_h = h * cos_a - w * sin_a
        if safe_w <= w * 0.5 or safe_h <= h * 0.5:
            scale = 1.0 / (cos_a + sin_a * max(w / h, h / w))
            safe_w, safe_h = w * scale, h * scale

    safe_w_norm = safe_w / w
    safe_h_norm = safe_h / h

    min_left = (1.0 - safe_w_norm) / 2.0
    min_top = (1.0 - safe_h_norm) / 2.0
    max_right = 1.0 - min_left
    max_bottom = 1.0 - min_top

    if target_ratio is None:
        return min_top, min_left, max_bottom, max_right

    safe_aspect = safe_w / safe_h
    if safe_aspect > target_ratio:
        crop_h_norm = safe_h_norm
        crop_w_norm = (safe_h * target_ratio) / w
    else:
        crop_w_norm = safe_w_norm
        crop_h_norm = (safe_w / target_ratio) / h

    left = cx_norm - crop_w_norm / 2.0
    top = cy_norm - crop_h_norm / 2.0

    left = max(min_left, min(left, max_right - crop_w_norm))
    top = max(min_top, min(top, max_bottom - crop_h_norm))

    return top, left, top + crop_h_norm, left + crop_w_norm

def write_darktable_xmp(raw_path, angle_deg, top, left, bottom, right):
    """
    Crea el archivo sidecar con la convención de nombres de Darktable (archivo.ARW.xmp)
    usando el bloque estándar crs: para que Darktable importe recorte y rotación de forma segura.
    """
    xmp_path = raw_path.parent / f"{raw_path.name}.xmp"
    dt_angle = -angle_deg

    xmp_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    xmp:Rating="0"
    xmpMM:DerivedFrom="{raw_path.name}"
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
    xmp_path.write_text(xmp_content, encoding="utf-8")
    return xmp_path

# --- INTERFAZ ---

st.title("Alpha & Omega — Enderezado y Recorte 100% RAW para Darktable")
st.caption("Genera archivos sidecar (.ARW.xmp) compatibles con Darktable sin alterar tus originales.")

with st.sidebar:
    st.header("Configuración")
    input_dir = st.text_input("Carpeta de tus RAW", value="./fotos_raw")

    st.divider()
    st.subheader("1. Enderezado")
    enable_straighten = st.checkbox("Enderezar horizonte automáticamente", value=True)
    max_angle = st.slider("Ángulo máximo permitido (°)", 1.0, 15.0, 7.0, 0.5)

    st.divider()
    st.subheader("2. Recorte y Centrado")
    aspect_option = st.selectbox(
        "Proporción de recorte",
        ["Original", "4:5 (Instagram Vertical)", "3:2 (Horizontal Clásico)", "2:3 (Retrato Clásico)", "16:9 (Cine / Pantalla)", "1:1 (Cuadrado)"]
    )
    ratio_map = {
        "Original": None,
        "4:5 (Instagram Vertical)": 4/5,
        "3:2 (Horizontal Clásico)": 3/2,
        "2:3 (Retrato Clásico)": 2/3,
        "16:9 (Cine / Pantalla)": 16/9,
        "1:1 (Cuadrado)": 1.0
    }
    enable_face_center = st.checkbox("Centrar en rostros detectados", value=True)

    st.divider()
    overwrite_xmp = st.checkbox("Sobrescribir si ya existe un .ARW.xmp", value=True)

valid_exts = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf"}
in_path = Path(input_dir)
raw_files = sorted([f for f in in_path.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]) if in_path.exists() else []

col_info, col_action = st.columns([3, 1])
with col_info:
    if not in_path.exists():
        st.warning(f"La carpeta `{input_dir}` no existe. Ingresa la ruta donde están tus archivos `.ARW`.")
    else:
        st.info(f"Se encontraron **{len(raw_files)} archivos RAW** en `{input_dir}`.")

with col_action:
    process_btn = st.button("GENERAR .ARW.XMP", disabled=(len(raw_files) == 0), use_container_width=True)

if process_btn and raw_files:
    progress_bar = st.progress(0)
    status_text = st.empty()
    log_area = st.container()
    target_ratio = ratio_map[aspect_option]
    processed = 0

    for idx, file_path in enumerate(raw_files):
        status_text.text(f"Analizando ({idx + 1}/{len(raw_files)}): {file_path.name}...")
        xmp_target = file_path.parent / f"{file_path.name}.xmp"

        if xmp_target.exists() and not overwrite_xmp:
            progress_bar.progress((idx + 1) / len(raw_files))
            continue

        try:
            img = load_raw_preview(file_path)
            h, w = img.shape[:2]

            angle = detect_horizon_angle(img, max_angle=max_angle) if enable_straighten else 0.0
            cx, cy, face_found = detect_subject_center_norm(img) if (enable_face_center and target_ratio is not None) else (0.5, 0.5, False)

            top, left, bottom, right = compute_xmp_crop_bounds(w, h, angle, target_ratio, cx, cy)
            write_darktable_xmp(file_path, angle, top, left, bottom, right)
            processed += 1

            if idx < 15:
                with log_area:
                    st.write(f"**{file_path.name}** → `{xmp_target.name}` | Ángulo: `{-angle:.2f}°` | Rostro: `{'Sí' if face_found else 'Centro'}`")

        except Exception as e:
            st.error(f"Error con {file_path.name}: {e}")

        progress_bar.progress((idx + 1) / len(raw_files))

    status_text.success(f"Listo. Se generaron {processed} archivos .ARW.xmp para Darktable.")
