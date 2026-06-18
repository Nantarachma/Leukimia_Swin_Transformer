import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from pathlib import Path
from model import SwinTinyT

# ======================
# SETTING
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "swin_transformer_Leukemia.pth"
CSS_PATH = "assets/style.css"
CLASS_NAMES = ["CLL", "Normal"]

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
# LOAD CSS
# ======================
def load_css(file_path: str):
    """Load external CSS file dan inject ke Streamlit."""
    css_file = Path(file_path)
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"File CSS tidak ditemukan: {file_path}")

load_css(CSS_PATH)

# ======================
# LOAD MODEL (cached)
# ======================
@st.cache_resource
def load_model():
    model = SwinTinyT(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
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
# HEADER
# ======================
st.markdown("""
<div class="header-container">
    <h1 class="header-title">Klasifikasi Sel Darah Putih</h1>
    <p class="header-subtitle">Deteksi Chronic Lymphocytic Leukemia (CLL) Berbasis Swin Transformer</p>
    <div class="header-badge">AI-Powered Medical Imaging</div>
</div>
""", unsafe_allow_html=True)

# ======================
# UPLOAD SECTION
# ======================
st.markdown('<div class="card-title">Upload Gambar Mikroskopis</div>', unsafe_allow_html=True)
st.markdown('<div class="card-subtitle">Format yang didukung: JPG, JPEG, PNG</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload Gambar",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

# ======================
# MAIN CONTENT
# ======================
if uploaded_file is None:
    st.markdown("""
    <div class="info-box">
         <strong>Petunjuk:</strong> Upload gambar mikroskopis sel darah putih untuk mendapatkan hasil klasifikasi otomatis antara <strong>CLL (Chronic Lymphocytic Leukemia)</strong> atau <strong>Normal</strong>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Prediksi", disabled=True)

else:
    image = Image.open(uploaded_file).convert("RGB")

    # Two column layout
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="card-title">Preview Gambar</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-subtitle">Gambar yang akan dianalisis</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

    with col2:
        st.markdown('<div class="card-title">Aksi</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-subtitle">Jalankan prediksi pada gambar</div>', unsafe_allow_html=True)

        # File info
        file_size_kb = uploaded_file.size / 1024
        st.markdown(f"""
        <div class="file-info-box">
            <div class="file-info-label">NAMA FILE</div>
            <div class="file-info-value">{uploaded_file.name}</div>
            <div class="file-info-label">UKURAN</div>
            <div class="file-info-value">{file_size_kb:.1f} KB</div>
            <div class="file-info-label">DIMENSI</div>
            <div class="file-info-value">{image.size[0]} × {image.size[1]} px</div>
        </div>
        """, unsafe_allow_html=True)

        predict_btn = st.button("Prediksi Sekarang")

    # Prediction
    if predict_btn:
        with st.spinner("Menganalisis gambar..."):
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = model(input_tensor)
                probs = F.softmax(output, dim=1)[0]

            cll_prob = probs[0].item() * 100
            normal_prob = probs[1].item() * 100

            # Determine prediction
            if cll_prob > normal_prob:
                pred_class = "CLL"
                pred_class_lower = "cll"
                pred_value = cll_prob
                pred_icon = "⚠️"
                pred_desc = "Chronic Lymphocytic Leukemia terdeteksi"
            else:
                pred_class = "Normal"
                pred_class_lower = "normal"
                pred_value = normal_prob
                pred_icon = "✅"
                pred_desc = "Sel darah putih dalam kondisi normal"

        st.markdown("<br>", unsafe_allow_html=True)

        # Result card
        st.markdown(f"""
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
        """, unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div class="info-box" style="margin-top: 20px;">
            ⚠️ <strong>Disclaimer:</strong> Hasil prediksi ini adalah output dari model AI dan tidak menggantikan diagnosis medis profesional. Selalu konsultasikan dengan dokter spesialis untuk diagnosis dan penanganan yang tepat.
        </div>
        """, unsafe_allow_html=True)

# ======================
# FOOTER
# ======================
st.markdown("""
<div class="footer">
    Powered by <strong>Swin Transformer</strong> · Built with Streamlit
</div>
""", unsafe_allow_html=True)
