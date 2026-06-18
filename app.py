import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
from model import SwinTinyT
from ood_maha import setup_ood, predict_with_ood
import textwrap
import os
import urllib.request

# ======================
# SETTING
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "swin_transformer_Leukemia.pth"
HF_MODEL_URL = "https://huggingface.co/nantarach/Leukimia_Swin/resolve/main/swin_transformer_Leukemia.pth"
CSS_PATH = "assets/style.css"
CLASS_NAMES = ["CLL", "Normal"]
OOD_THRESHOLD = 50.0

# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="Klasifikasi Sel Darah Putih",
    page_icon="🩸",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ======================
# HELPER HTML
# ======================
def html(content):
    content = textwrap.dedent(content).strip()
    content = "\n".join(line.strip() for line in content.splitlines())
    st.markdown(content, unsafe_allow_html=True)

# ======================
# LOAD CSS
# ======================
def load_css(file_path):
    css_file = Path(file_path)

    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"File CSS tidak ditemukan: {file_path}")

load_css(CSS_PATH)

# ======================
# LOAD MODEL
# ======================
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.info("Model tidak ditemukan lokal. Mengunduh model dari Hugging Face...")
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        
        def reporthook(block_num, block_size, total_size):
            read_so_far = block_num * block_size
            if total_size > 0:
                percent = min(1.0, read_so_far / total_size)
                progress_bar.progress(percent)
                status_text.text(f"Mengunduh: {percent * 100:.1f}% ({read_so_far / (1024 * 1024):.1f} MB dari {total_size / (1024 * 1024):.1f} MB)")
            else:
                status_text.text(f"Mengunduh: {read_so_far / (1024 * 1024):.1f} MB...")
                
        try:
            temp_path = MODEL_PATH + ".tmp"
            urllib.request.urlretrieve(HF_MODEL_URL, temp_path, reporthook)
            os.rename(temp_path, MODEL_PATH)
            st.success("Unduhan selesai!")
            progress_bar.empty()
            status_text.empty()
        except Exception as e:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            st.error(f"Gagal mengunduh model: {e}")
            raise e

    model = SwinTinyT(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# ======================
# TRANSFORM
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# ======================
# SETUP OOD
# ======================
with st.spinner("Menyiapkan OOD detector, mohon tunggu..."):
    setup_ood(model)

# ======================
# HEADER
# ======================
html("""
<div class="header-container">
<div class="header-title">Klasifikasi Sel Darah Putih</div>
<div class="header-subtitle">Deteksi Chronic Lymphocytic Leukemia (CLL) Berbasis Swin Transformer</div>
<div class="header-badge">AI-Powered Medical Imaging</div>
</div>
""")

# ======================
# UPLOAD SECTION
# ======================
html("""
<div class="section-title">Upload Gambar Mikroskopis</div>
<div class="section-subtitle">Format yang didukung: JPG, JPEG, PNG</div>
""")

uploaded_file = st.file_uploader(
    "Upload Gambar",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

# ======================
# MAIN CONTENT
# ======================
if uploaded_file is None:
    html("""
<div class="info-box">
<strong>Petunjuk:</strong> Upload gambar mikroskopis sel darah putih untuk mendapatkan hasil klasifikasi otomatis antara
<strong>CLL (Chronic Lymphocytic Leukemia)</strong> atau <strong>Normal</strong>.
</div>
""")

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Prediksi", disabled=True)

else:
    image = Image.open(uploaded_file).convert("RGB")
    file_size_kb = uploaded_file.size / 1024

    col1, col2 = st.columns([1, 1])

    with col1:
        html("""
<div class="card-title">Preview Gambar</div>
<div class="card-subtitle">Gambar yang akan dianalisis</div>
""")
        st.image(image, use_container_width=True)

    with col2:
        html("""
<div class="card-title">Aksi</div>
<div class="card-subtitle">Jalankan prediksi pada gambar</div>
""")

        html(f"""
<div class="file-info-box">
<div class="file-info-label">NAMA FILE</div>
<div class="file-info-value">{uploaded_file.name}</div>
<div class="file-info-label">UKURAN</div>
<div class="file-info-value">{file_size_kb:.1f} KB</div>
<div class="file-info-label">DIMENSI</div>
<div class="file-info-value">{image.size[0]} × {image.size[1]} px</div>
</div>
""")

        predict_btn = st.button("Prediksi Sekarang")

    if predict_btn:
        with st.spinner("Memvalidasi & menganalisis gambar..."):
            result = predict_with_ood(
                image=image,
                model=model,
                transform=transform,
                device=DEVICE,
                threshold=OOD_THRESHOLD
            )

        is_id = not result["is_ood"]
        st.markdown("<br>", unsafe_allow_html=True)

        if not is_id:
            html(f"""
<div class="result-card">
<div class="result-header">
<div class="result-title">Citra Ditolak</div>
</div>

<div class="prediction-badge cll">
<div class="prediction-label cll">🚫 INPUT TIDAK VALID</div>
<div class="prediction-value cll small-text">Bukan Citra Sel Darah Putih</div>
</div>
""")
        else:
            probs = result["probs"]

            cll_prob = probs[0].item() * 100
            normal_prob = probs[1].item() * 100

            if cll_prob > normal_prob:
                pred_class = "CLL"
                pred_class_lower = "cll"
                pred_icon = "⚠️"
                pred_desc = "Chronic Lymphocytic Leukemia terdeteksi"
            else:
                pred_class = "Normal"
                pred_class_lower = "normal"
                pred_icon = "✅"
                pred_desc = "Sel darah putih dalam kondisi normal"

            html(f"""
<div class="result-card">
<div class="result-header">
<div class="result-title">Hasil Prediksi</div>
<div class="result-subtitle">Analisis berbasis Swin Transformer</div>
</div>

<div class="prediction-badge {pred_class_lower}">
<div class="prediction-label {pred_class_lower}">{pred_icon} Prediksi</div>
<div class="prediction-value {pred_class_lower}">{pred_class}</div>
<div class="prediction-confidence">{pred_desc}</div>
</div>

<div class="prob-container">
<div class="prob-row">
<div class="prob-header">
<span class="prob-name">CLL (Chronic Lymphocytic Leukemia)</span>
<span class="prob-percent">{cll_prob:.2f}%</span>
</div>
<div class="prob-bar-bg">
<div class="prob-bar-fill cll" style="width: {cll_prob}%;"></div>
</div>
</div>

<div class="prob-row">
<div class="prob-header">
<span class="prob-name">Normal</span>
<span class="prob-percent">{normal_prob:.2f}%</span>
</div>
<div class="prob-bar-bg">
<div class="prob-bar-fill normal" style="width: {normal_prob}%;"></div>
</div>
</div>
</div>
</div>
""")

            # st.markdown("### Detail Validasi OOD")

            # col_a, col_b = st.columns(2)

            # with col_a:
            #     st.metric("Mahalanobis Distance", f"{result['distance']:.4f}")

            # with col_b:
            #     st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

            html("""
<div class="info-box disclaimer-box">
⚠️ <strong>Disclaimer:</strong> Hasil prediksi ini adalah output dari model dan tidak menggantikan diagnosis medis profesional. Selalu konsultasikan dengan dokter spesialis untuk diagnosis dan penanganan yang tepat.
</div>
""")

# ======================
# FOOTER
# ======================
html("""
<div class="footer">
Powered by <strong>Swin Transformer</strong> · OOD Filter (Mahalanobis Distance)
</div>
""")