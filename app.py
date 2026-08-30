"""
Prasasti Canggal Reader
YOLOv8s + Rule-based IAST Transliteration
Cara jalankan: streamlit run app.py
"""

import streamlit as st
import tempfile
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd
import json
from ultralytics import YOLO

# ============================================================
# PATH KONFIGURASI (RELATIVE - agar portable untuk hosting)
# ============================================================
BASE_DIR = Path(__file__).parent
MODEL_PATH = str(BASE_DIR / "models" / "best.pt")
CLASSES_PATH = str(BASE_DIR / "models" / "classes.txt")
IAST_MAPPING_PATH = str(BASE_DIR / "models" / "iast_mapping.json")

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Prasasti Canggal Reader",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS - TEMA VINTAGE SEPIA
# ============================================================
st.markdown("""
<style>
    /* ============= BACKGROUND UTAMA ============= */
    .stApp {
        background: linear-gradient(135deg, #1A1410 0%, #2A1810 50%, #1A1410 100%);
        color: #E8D5A2;
    }
    
    /* ============= SIDEBAR ============= */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2A1810 0%, #3D2817 100%);
        border-right: 2px solid #8B6F47;
    }
    
    [data-testid="stSidebar"] * {
        color: #E8D5A2 !important;
    }
    
    /* ============= HEADING ============= */
    h1, h2, h3 {
        color: #D4A017 !important;
        font-family: 'Georgia', serif !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
    }
    
    h1 {
        border-bottom: 2px solid #8B6F47;
        padding-bottom: 10px;
    }
    
    /* ============= TEXT ============= */
    p, span, div, label {
        color: #E8D5A2 !important;
        font-family: 'Georgia', serif !important;
    }
    
    /* ============= BUTTONS UMUM ============= */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #D4A017 0%, #B8860B 100%) !important;
        color: #1A1410 !important;
        border: 1px solid #8B6F47 !important;
        font-weight: bold !important;
        font-family: 'Georgia', serif !important;
        border-radius: 4px !important;
        padding: 8px 16px !important;
        transition: all 0.3s !important;
    }
    
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #F4C430 0%, #D4A017 100%) !important;
        box-shadow: 0 4px 8px rgba(212, 160, 23, 0.4) !important;
        transform: translateY(-1px);
    }
    
    /* ============= HIDE SEMUA MATERIAL ICONS TEXT (global) ============= */
    /* Root cause "keyboard_arrow_right", "keyboard_double_" dsb muncul: */
    /* font Material Icons tidak ter-load, browser render string mentah   */
    span[data-testid="stIconMaterial"],
    span.material-icons,
    span.material-icons-outlined,
    span[class*="material-symbols"],
    [class*="stIconMaterial"] {
        font-family: 'Material Symbols Outlined', 'Material Icons', 'Material Icons Outlined' !important;
        font-weight: normal !important;
        font-style: normal !important;
        line-height: 1 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        direction: ltr !important;
        -webkit-font-feature-settings: 'liga' !important;
        -webkit-font-smoothing: antialiased !important;
        font-feature-settings: 'liga' !important;
    }
    
    /* Kalau font tetap tidak ter-load (offline / CDN block), sembunyikan */
    /* Fallback: kalau font gagal render icon, browser show text - kita hide */
    @supports not (font-variation-settings: normal) {
        span[data-testid="stIconMaterial"] {
            font-size: 0 !important;
            width: 0 !important;
        }
    }
    
    /* ============= COLLAPSE SIDEBAR BUTTON - HIDE TEXT MATERIAL ICON ============= */
    /* Button collapse/expand sidebar sering munculin "keyboard_double_arrow_left" */
    [data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"],
    [data-testid="collapsedControl"] span[data-testid="stIconMaterial"],
    button[kind="header"] span[data-testid="stIconMaterial"] {
        font-size: 24px !important;
        color: #D4A017 !important;
    }
    
    /* Fallback nuclear: kalau masih tampil sebagai text, force hide */
    [data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"]:not(:defined),
    [data-testid="collapsedControl"] span[data-testid="stIconMaterial"]:not(:defined) {
        display: none !important;
    }
    
    /* ============= FILE UPLOADER - FIX DOUBLE UPLOAD BUTTON ============= */
    [data-testid="stFileUploader"] {
        background: rgba(61, 40, 23, 0.5);
        border: 2px dashed #D4A017;
        border-radius: 8px;
        padding: 10px;
    }
    
    section[data-testid="stFileUploaderDropzone"] {
        background: rgba(26, 20, 16, 0.6) !important;
        border: 1px dashed #8B6F47 !important;
        padding: 20px !important;
    }
    
    section[data-testid="stFileUploaderDropzone"] svg {
        display: none !important;
    }
    
    /* Button DI DALAM dropzone (Browse Files) - style biasa, tidak diganti text */
    section[data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(135deg, #D4A017 0%, #B8860B 100%) !important;
        color: #1A1410 !important;
        border: none !important;
        border-radius: 4px !important;
        padding: 8px 20px !important;
        font-weight: bold !important;
        font-family: 'Georgia', serif !important;
    }
    
    /* Hide SVG di button dropzone */
    section[data-testid="stFileUploaderDropzone"] button svg {
        display: none !important;
    }
    
    /* Text hint di dropzone */
    section[data-testid="stFileUploaderDropzone"] > div > span,
    section[data-testid="stFileUploaderDropzone"] > div > small {
        color: #E8D5A2 !important;
        font-family: 'Georgia', serif !important;
    }
    
    /* Hide button "Upload" tambahan yang muncul setelah file dipilih */
    /* Streamlit versi baru render submit button - kita ga butuh */
    [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"]:not(section[data-testid="stFileUploaderDropzone"] *) {
        display: none !important;
    }
    
    /* Alternative: hide button "Upload" secondary di luar dropzone */
    [data-testid="stFileUploader"] > div > div > button {
        display: none !important;
    }
    
    /* File info card (nama + size) */
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFileData"] {
        background: rgba(42, 24, 16, 0.7) !important;
        border: 1px solid #8B6F47 !important;
        border-radius: 4px !important;
        padding: 8px !important;
    }
    
    [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploaderFileData"] * {
        color: #E8D5A2 !important;
        font-family: 'Georgia', serif !important;
    }
    
    /* ============= SLIDER - FORCE OVERRIDE MERAH ============= */
    [data-testid="stSlider"] * {
        --slider-color: #D4A017 !important;
    }
    
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
        background: #3D2817 !important;
    }
    
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {
        background: linear-gradient(90deg, #B8860B, #D4A017) !important;
    }
    
    [data-testid="stSlider"] div[role="progressbar"],
    [data-testid="stSlider"] div[role="progressbar"] > div {
        background: linear-gradient(90deg, #B8860B, #D4A017) !important;
        background-color: #D4A017 !important;
    }
    
    [data-testid="stSlider"] div[role="slider"] {
        background-color: #D4A017 !important;
        background: #D4A017 !important;
        border: 2px solid #F4E4B8 !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.4) !important;
    }
    
    [data-testid="stSlider"] div[role="slider"] > div,
    [data-testid="stSlider"] div[data-testid="stThumbValue"] {
        background: transparent !important;
        background-color: transparent !important;
        color: #F4E4B8 !important;
        font-weight: bold !important;
        text-shadow: 1px 1px 3px rgba(0,0,0,0.8) !important;
        padding: 0 !important;
    }
    
    [data-testid="stSlider"] [style*="rgb(255, 43, 43)"],
    [data-testid="stSlider"] [style*="rgb(255,43,43)"],
    [data-testid="stSlider"] [style*="#ff2b2b"] {
        background: #D4A017 !important;
        background-color: #D4A017 !important;
    }
    
    [data-testid="stSlider"] {
        --primary-color: #D4A017 !important;
    }
    
    /* ============= METRICS ============= */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(61, 40, 23, 0.7) 0%, rgba(42, 24, 16, 0.7) 100%);
        border: 1px solid #8B6F47;
        border-radius: 8px;
        padding: 12px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    [data-testid="stMetricValue"] {
        color: #D4A017 !important;
        font-family: 'Georgia', serif !important;
        font-size: 2em !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #C9A961 !important;
    }
    
    /* ============= INFO/WARNING/SUCCESS BOXES ============= */
    div[data-baseweb="notification"] {
        background: rgba(61, 40, 23, 0.7) !important;
        border-left: 4px solid #D4A017 !important;
        color: #E8D5A2 !important;
    }
    
    /* ============= TEXT AREA ============= */
    .stTextArea textarea {
        background: rgba(26, 20, 16, 0.8) !important;
        color: #F4E4B8 !important;
        border: 1px solid #8B6F47 !important;
        font-family: 'Georgia', serif !important;
        font-size: 1.1em !important;
        line-height: 1.8 !important;
    }
    
    /* ============= EXPANDER - CUSTOM ARROW, HIDE MATERIAL ICON ============= */
    [data-testid="stExpander"] {
        background: rgba(61, 40, 23, 0.4);
        border: 1px solid #8B6F47;
        border-radius: 6px;
    }
    
    /* Hide default Material icon di expander */
    [data-testid="stExpander"] summary span[data-testid="stIconMaterial"],
    [data-testid="stExpander"] summary span.material-icons,
    [data-testid="stExpander"] details summary [class*="stIconMaterial"] {
        display: none !important;
    }
    
    /* Custom arrow ▶ */
    [data-testid="stExpander"] summary::before,
    [data-testid="stExpander"] details summary::before {
        content: "▶" !important;
        color: #D4A017 !important;
        margin-right: 8px !important;
        font-size: 12px !important;
        display: inline-block !important;
        transition: transform 0.2s !important;
    }
    
    /* Rotate arrow saat expander terbuka */
    [data-testid="stExpander"] details[open] summary::before {
        transform: rotate(90deg) !important;
    }
    
    [data-testid="stExpander"] summary {
        color: #D4A017 !important;
        font-weight: bold !important;
    }
    
    /* ============= DIVIDER ============= */
    hr {
        border-color: #8B6F47 !important;
        margin: 20px 0 !important;
    }
    
    /* ============= CAPTION ============= */
    .stCaption {
        color: #C9A961 !important;
        font-style: italic;
    }
    
    /* ============= CODE BLOCK ============= */
    code {
        background: rgba(212, 160, 23, 0.15) !important;
        color: #F4E4B8 !important;
        padding: 2px 6px !important;
        border-radius: 3px !important;
        font-family: 'Consolas', monospace !important;
    }
    
    /* ============= HIDE STREAMLIT BRANDING ============= */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    [data-testid="stTooltipIcon"] {
        display: none !important;
    }
    
    /* ============= TITLE STYLING ============= */
    .app-title {
        font-family: 'Georgia', serif;
        color: #D4A017;
        text-align: center;
        font-size: 2.5em;
        letter-spacing: 2px;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.7);
        margin-bottom: 5px;
    }
    
    .app-subtitle {
        text-align: center;
        color: #C9A961;
        font-style: italic;
        font-family: 'Georgia', serif;
        margin-bottom: 30px;
        border-bottom: 1px solid #8B6F47;
        padding-bottom: 20px;
    }
</style>

<!-- Load Material Icons font (fallback kalau CDN Streamlit ke-block) -->
<link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined" rel="stylesheet">
""", unsafe_allow_html=True)

# ============================================================
# LOAD RESOURCES (CACHED)
# ============================================================
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

@st.cache_resource
def load_iast_mapping():
    with open(IAST_MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_classes():
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# ============================================================
# FUNGSI COMBINE_SYLLABLE
# ============================================================
def combine_syllable(components, iast_map):
    if not components:
        return ""
    base_consonant = None
    conjuncts = []
    vowel_sign = None
    has_virama = False
    markers = []
    independent_vowel = None
    punctuation = None
    for comp in components:
        if comp not in iast_map:
            continue
        t = iast_map[comp]["type"]
        if t == "consonant":
            if base_consonant is None:
                base_consonant = comp
        elif t == "conjunct":
            conjuncts.append(comp)
        elif t == "vowel_sign":
            vowel_sign = comp
        elif t == "killer":
            has_virama = True
        elif t == "marker":
            markers.append(comp)
        elif t == "vowel_independent":
            independent_vowel = comp
        elif t == "punctuation":
            punctuation = comp
    result = ""
    if independent_vowel is not None:
        result = iast_map[independent_vowel]["char"]
        for m in markers:
            result += iast_map[m]["char"]
        return result
    if punctuation is not None and base_consonant is None:
        return iast_map[punctuation]["char"]
    if base_consonant is not None:
        base_char = iast_map[base_consonant]["char"]
        base_consonant_only = base_char[:-1]
        cluster = base_consonant_only
        for conj in conjuncts:
            cluster += iast_map[conj]["char"]
        if has_virama:
            vowel = ""
        elif vowel_sign is not None:
            vowel = iast_map[vowel_sign]["char"]
        else:
            vowel = "a"
        result = cluster + vowel
        for m in markers:
            result += iast_map[m]["char"]
    return result

# ============================================================
# ASSIGN HYBRID
# ============================================================
def assign_hybrid(boxes_df, iast_map):
    df = boxes_df.copy().reset_index(drop=True)
    df["type"] = df["class_name"].map(lambda c: iast_map.get(c, {}).get("type", "unknown"))
    anchor_types = {"consonant", "vowel_independent", "punctuation"}
    df["is_anchor"] = df["type"].isin(anchor_types)
    anchor_indices = df[df["is_anchor"]].index.tolist()
    non_anchor_indices = df[~df["is_anchor"]].index.tolist()
    anchor_groups = {a: [df.iloc[a]["class_name"]] for a in anchor_indices}
    forced = []
    if not anchor_indices:
        return anchor_groups, forced
    anchor_df = df.iloc[anchor_indices]
    median_h = anchor_df["height"].median()
    median_w = anchor_df["width"].median()
    for nai in non_anchor_indices:
        comp = df.iloc[nai]
        comp_x, comp_y = comp["x_center"], comp["y_center"]
        comp_class = comp["class_name"]
        comp_type = comp["type"]
        best_anchor = None
        best_score = float("inf")
        for ai in anchor_indices:
            anchor = df.iloc[ai]
            ax, ay = anchor["x_center"], anchor["y_center"]
            dx, dy = comp_x - ax, comp_y - ay
            if comp_class in ["diakritik_e", "diakritik_ai", "diakritik_o", "diakritik_au"]:
                if dx > median_w * 0.5 or abs(dy) > median_h * 1.0:
                    continue
                score = abs(dx + median_w * 0.5) + abs(dy) * 0.5
            elif comp_type == "vowel_sign":
                if abs(dx) > median_w * 0.7 or abs(dy) > median_h * 1.2:
                    continue
                score = abs(dx) + abs(dy) * 0.7
            elif comp_type == "conjunct":
                if abs(dx) > median_w * 0.8:
                    continue
                if dy < -median_h * 0.3 or dy > median_h * 1.8:
                    continue
                score = abs(dx) + abs(dy - median_h * 0.5) * 0.5
            elif comp_type == "marker":
                if abs(dx) > median_w * 1.5 or abs(dy) > median_h * 1.0:
                    continue
                score = abs(dx) + abs(dy)
            else:
                score = (dx**2 + dy**2) ** 0.5
                if score > median_h * 2:
                    continue
            if score < best_score:
                best_score = score
                best_anchor = ai
        if best_anchor is None:
            for ai in anchor_indices:
                anchor = df.iloc[ai]
                ax, ay = anchor["x_center"], anchor["y_center"]
                dist = ((comp_x - ax)**2 + (comp_y - ay)**2) ** 0.5
                if dist < best_score:
                    best_score = dist
                    best_anchor = ai
            if best_anchor is not None:
                forced.append({
                    "component": comp_class,
                    "forced_to": df.iloc[best_anchor]["class_name"],
                    "distance": best_score,
                })
        if best_anchor is not None:
            anchor_groups[best_anchor].append(comp_class)
    return anchor_groups, forced


def boxes_to_iast(boxes_data, iast_map, patch_size=640):
    if not boxes_data:
        return {"text": "", "lines": [], "syllables_per_line": [],
                "components_per_syllable": [], "forced_assignments": []}
    df = pd.DataFrame(boxes_data)
    if df["x_center"].max() <= 1.0:
        df["x_center"] = df["x_center"] * patch_size
        df["y_center"] = df["y_center"] * patch_size
        df["width"] = df["width"] * patch_size
        df["height"] = df["height"] * patch_size
    df = df.reset_index(drop=True)
    anchor_groups, forced = assign_hybrid(df, iast_map)
    if not anchor_groups:
        return {"text": "", "lines": [], "syllables_per_line": [],
                "components_per_syllable": [], "forced_assignments": forced}
    df["type"] = df["class_name"].map(lambda c: iast_map.get(c, {}).get("type", "unknown"))
    anchor_indices = list(anchor_groups.keys())
    anchor_df = df.iloc[anchor_indices].copy()
    anchor_df["orig_idx"] = anchor_indices
    anchor_df = anchor_df.sort_values("y_center").reset_index(drop=True)
    median_h = anchor_df["height"].median()
    threshold = median_h * 0.6
    lines_of_anchors = []
    current = [0]
    for i in range(1, len(anchor_df)):
        gap = anchor_df.iloc[i]["y_center"] - anchor_df.iloc[i-1]["y_center"]
        if gap > threshold:
            lines_of_anchors.append(current)
            current = [i]
        else:
            current.append(i)
    if current:
        lines_of_anchors.append(current)
    all_lines_text, all_syllables, all_components = [], [], []
    for line_indices in lines_of_anchors:
        line_anchors = anchor_df.iloc[line_indices].sort_values("x_center")
        line_syllables, line_components = [], []
        for _, anchor_row in line_anchors.iterrows():
            components = anchor_groups[anchor_row["orig_idx"]]
            syllable = combine_syllable(components, iast_map)
            line_syllables.append(syllable)
            line_components.append(components)
        all_lines_text.append("".join(line_syllables))
        all_syllables.append(line_syllables)
        all_components.append(line_components)
    return {
        "text": "\n".join(all_lines_text),
        "lines": all_lines_text,
        "syllables_per_line": all_syllables,
        "components_per_syllable": all_components,
        "forced_assignments": forced,
    }


# ============================================================
# FUNGSI DRAWING - PALETTE VINTAGE SEPIA
# ============================================================
def draw_predictions(img, pred_boxes, iast_map):
    img_copy = img.copy()
    draw = ImageDraw.Draw(img_copy)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
    color_map = {
        "consonant": (212, 160, 23),
        "conjunct": (139, 111, 71),
        "vowel_sign": (233, 196, 106),
        "vowel_independent": (196, 155, 97),
        "marker": (231, 111, 81),
        "killer": (176, 58, 46),
        "punctuation": (168, 141, 96),
        "unknown": (128, 128, 128),
    }
    for box in pred_boxes:
        x1, y1, x2, y2 = box["xyxy"]
        cls_name = box["class_name"]
        conf = box["conf"]
        cls_type = iast_map.get(cls_name, {}).get("type", "unknown")
        color = color_map.get(cls_type, (128, 128, 128))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{cls_name} {conf:.2f}"
        try:
            text_w = len(label) * 7
            draw.rectangle([x1, y1 - 16, x1 + text_w, y1], fill=color)
            draw.text((x1, y1 - 15), label, fill=(26, 20, 16), font=font)
        except:
            pass
    return img_copy


# ============================================================
# TITLE
# ============================================================
st.markdown('<h1 class="app-title">PRASASTI CANGGAL READER</h1>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">OCR Aksara Pallawa dengan YOLOv8 &amp; Rule-based IAST Transliteration</p>', unsafe_allow_html=True)

# ============================================================
# LOAD RESOURCES
# ============================================================
try:
    model = load_model()
    iast_map = load_iast_mapping()
    class_names_app = load_classes()
except Exception as e:
    st.error(f"Gagal load resources: {e}")
    st.info("Pastikan folder `models/` berisi `best.pt`, `classes.txt`, dan `iast_mapping.json`")
    st.stop()

# ============================================================
# SIDEBAR - KONFIGURASI + UPLOADER
# ============================================================
with st.sidebar:
    st.markdown("### Konfigurasi Deteksi")
    conf_threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.25, 0.05)
    iou_threshold = st.slider("IoU Threshold (NMS)", 0.1, 0.9, 0.5, 0.05)
    
    st.markdown("---")
    st.markdown("### Upload Foto Prasasti")
    uploaded_file = st.file_uploader(
        "file_uploader",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    
    st.markdown("---")
    st.markdown("### Info Model")
    st.markdown(f"""
- **Arsitektur**: YOLOv8s  
- **Kelas**: {len(class_names_app)} aksara Pallawa  
- **Dataset**: Prasasti Canggal (654 Śaka / 732 M)  
- **Orientasi**: Portrait
    """)
    
    st.markdown("---")
    st.markdown("### Tips Pemakaian")
    st.markdown("""
- Upload dalam orientasi **portrait**
- Ukuran optimal: patch 640×640 atau foto full-res
- Threshold default 0.25 (F1 optimum)
- Untuk foto besar, aksara terlalu kecil bisa terlewat
    """)

# ============================================================
# MAIN AREA
# ============================================================
if uploaded_file is None:
    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_b:
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; background: rgba(61, 40, 23, 0.3); 
                    border-radius: 12px; border: 2px dashed #8B6F47; margin-top: 40px;">
            <h2 style="color: #D4A017 !important;">Mulai dari Sidebar</h2>
            <p style="color: #E8D5A2; font-size: 1.1em; margin-top: 20px;">
                Upload foto prasasti pada panel kiri untuk memulai analisis.
            </p>
            <p style="color: #C9A961; font-style: italic; margin-top: 30px;">
                Sistem akan mendeteksi aksara Pallawa dan merekonstruksi transliterasi IAST secara otomatis.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### Panduan Singkat")
        st.markdown("""
        1. **Upload foto** prasasti melalui panel sidebar (kiri)
        2. **Sesuaikan** Confidence Threshold sesuai kebutuhan
        3. **Lihat hasil** deteksi bounding box dan transliterasi IAST
        4. **Expand detail** untuk audit per suku kata
        """)
        
        st.markdown("### Referensi Historis")
        st.markdown("""
        Prasasti Canggal berasal dari tahun **654 Śaka (732 M)**, ditemukan di Gunung Wukir, 
        Magelang. Berisi 12 klausa teks Sansekerta dengan aksara Pallawa akhir, mencatat pendirian 
        lingga Śiva oleh **Raja Sanjaya**, pendiri Wangsa Mataram Hindu.
        """)

else:
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        img = Image.open(tmp_path).convert("RGB")
        orig_w, orig_h = img.size
        orientation = "portrait" if orig_h > orig_w else "landscape"
        
        st.info(f"**{uploaded_file.name}** — {orig_w}×{orig_h}px ({orientation})")
        
        with st.spinner("Menjalankan YOLO detection..."):
            results = model.predict(
                source=tmp_path,
                imgsz=640,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
            )[0]
        
        pred_boxes = []
        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()
                xywh = box.xywh[0].tolist()
                pred_boxes.append({
                    "class_id": cls_id,
                    "class_name": class_names_app[cls_id],
                    "conf": conf,
                    "xyxy": xyxy,
                    "x_center": xywh[0],
                    "y_center": xywh[1],
                    "width": xywh[2],
                    "height": xywh[3],
                })
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("#### Foto Asli")
            st.image(img, use_container_width=True)
        
        with col2:
            st.markdown(f"#### Deteksi ({len(pred_boxes)} boxes)")
            img_annotated = draw_predictions(img, pred_boxes, iast_map)
            st.image(img_annotated, use_container_width=True)
        
        st.markdown("---")
        
        st.markdown("### Hasil Transliterasi IAST")
        
        if pred_boxes:
            boxes_for_iast = [{
                "class_name": b["class_name"],
                "x_center": b["x_center"],
                "y_center": b["y_center"],
                "width": b["width"],
                "height": b["height"],
            } for b in pred_boxes]
            
            result = boxes_to_iast(boxes_for_iast, iast_map, patch_size=max(orig_w, orig_h))
            
            if result["text"]:
                col_a, col_b, col_c, col_d = st.columns(4)
                with col_a:
                    st.metric("Baris", len(result["lines"]))
                with col_b:
                    total_syl = sum(len(s) for s in result["syllables_per_line"])
                    st.metric("Suku Kata", total_syl)
                with col_c:
                    st.metric("Komponen", len(pred_boxes))
                with col_d:
                    st.metric("Forced", len(result["forced_assignments"]))
                
                st.text_area(
                    "Transliterasi:",
                    value=result["text"],
                    height=200,
                    key="iast_output",
                )
                
                with st.expander("Detail per Suku Kata"):
                    for line_idx, (line, syllables, components) in enumerate(zip(
                        result["lines"], result["syllables_per_line"], result["components_per_syllable"]
                    )):
                        st.markdown(f"**Baris {line_idx + 1}:** `{line}`")
                        for syl_idx, (syl, comps) in enumerate(zip(syllables, components)):
                            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;- Suku {syl_idx + 1}: `{syl}` &larr; [{' + '.join(comps)}]", unsafe_allow_html=True)
                        st.markdown("---")
                
                if result["forced_assignments"]:
                    with st.expander(f"Forced Assignments ({len(result['forced_assignments'])})"):
                        st.markdown("Komponen yang tidak match aturan strict, di-force ke anchor terdekat berdasarkan jarak Euclidean:")
                        for fa in result["forced_assignments"]:
                            st.markdown(f"- `{fa['component']}` &rarr; `{fa['forced_to']}` (jarak {fa['distance']:.1f}px)")
            else:
                st.warning("Tidak ada teks yang bisa direkonstruksi dari deteksi ini.")
        else:
            st.warning("Tidak ada aksara terdeteksi. Coba turunkan **Confidence Threshold** di sidebar.")
    
    finally:
        try:
            os.unlink(tmp_path)
        except:
            pass

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<p style='text-align: center; color: #8B6F47; font-style: italic; font-size: 0.9em;'>
Deciphera | YOLOv8s + Rule-based IAST Transliteration | Prasasti Canggal 654 Śaka (732 M)
</p>
""", unsafe_allow_html=True)