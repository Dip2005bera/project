import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image

def gray_world_white_balance(img):
    """Reduce color cast using a simple gray-world channel normalization."""
    x = img.astype(np.float32)
    means = x.mean(axis=(0, 1))
    target = float(means.mean())
    scale = target / (means + 1e-6)
    x = x * scale.reshape(1, 1, 3)
    return np.clip(x, 0, 255).astype(np.uint8)

def enhance_underwater(img_bgr, clip_limit=2.0, tile_grid=8, gamma=0.9,
                       sharpen_amount=0.35):
    """
    Classical enhancement pipeline:
    1) gray-world white balance
    2) CLAHE on the LAB luminance channel
    3) gamma correction
    4) mild unsharp masking
    """
    balanced = gray_world_white_balance(img_bgr)

    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid), int(tile_grid))
    )
    l_enhanced = clahe.apply(l_channel)
    contrast = cv2.cvtColor(
        cv2.merge((l_enhanced, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR
    )

    gamma = max(float(gamma), 0.05)
    lut = np.array([
        np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255)
        for i in range(256)
    ], dtype=np.uint8)
    corrected = cv2.LUT(contrast, lut)

    blurred = cv2.GaussianBlur(corrected, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(
        corrected, 1.0 + float(sharpen_amount),
        blurred, -float(sharpen_amount), 0
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

st.set_page_config(page_title="Underwater Image Enhancement", page_icon="🌊",
                   layout="wide")
st.title("🌊 Underwater Image Enhancement and Restoration System")
st.write(
    "Upload an underwater photograph to reduce color cast, improve local contrast, "
    "adjust brightness and gently sharpen details."
)
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])

with st.sidebar:
    st.header("Enhancement settings")
    clip = st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, 0.1)
    grid = st.slider("CLAHE tile grid size", 4, 16, 8, 1)
    gamma = st.slider("Gamma correction", 0.50, 1.50, 0.90, 0.05)
    sharp = st.slider("Sharpening strength", 0.0, 0.8, 0.35, 0.05)

if uploaded is not None:
    raw_bytes = np.frombuffer(uploaded.read(), np.uint8)
    image_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("The selected file could not be read as an image.")
    else:
        result_bgr = enhance_underwater(
            image_bgr, clip_limit=clip, tile_grid=grid,
            gamma=gamma, sharpen_amount=sharp
        )
        left, right = st.columns(2)
        with left:
            st.subheader("Original image")
            st.image(bgr_to_rgb(image_bgr), use_container_width=True)
        with right:
            st.subheader("Enhanced image")
            st.image(bgr_to_rgb(result_bgr), use_container_width=True)

        ok, encoded = cv2.imencode(".png", result_bgr)
        if ok:
            st.download_button(
                "Download enhanced image",
                data=encoded.tobytes(),
                file_name="enhanced_underwater_image.png",
                mime="image/png"
            )
        st.caption(
            "Note: enhancement is image-dependent. Review the output for unnatural "
            "colors, noise amplification or over-sharpening."
        )
else:
    st.info("Upload an underwater image to begin.")
