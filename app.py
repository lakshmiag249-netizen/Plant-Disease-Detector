import os

import streamlit as st
from matplotlib import colormaps
from PIL import Image

from predict import (LITE_MODE, MODEL_PATHS, THRESHOLD, T, is_known,
                     load_model, predict_image, preprocess)

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detector")
st.write("Upload a clear photo of a single leaf to detect disease.")

ADVICE = {
    "healthy": "The plant looks healthy. Keep up regular watering and monitoring.",
    "Late_blight": "Remove infected leaves, avoid overhead watering, and consider a suitable fungicide.",
    "Early_blight": "Remove affected leaves, rotate crops, and improve air circulation.",
    "Powdery_mildew": "Improve airflow, avoid wetting leaves, and use sulfur-based or neem treatments.",
    "Bacterial_spot": "Avoid working with wet plants, remove infected leaves, and use copper-based sprays.",
    "Leaf_Mold": "Reduce humidity, ventilate well, and remove infected foliage.",
    "Black_rot": "Prune infected parts and destroy them; apply a recommended fungicide.",
}


def pretty(label):
    plant, _, disease = label.partition("___")
    return plant.replace("_", " "), disease.replace("_", " ")


def get_advice(label):
    for key, tip in ADVICE.items():
        if key.lower() in label.lower():
            return tip
    return "Consult a local agricultural expert for a confirmed diagnosis and treatment."


@st.cache_resource
def get_gradcam(path):
    from gradcam import make_gradcam_fn      # imported only when needed (saves memory)
    return make_gradcam_fn(load_model(path))


def heatmap_overlay(arr, cam, alpha=0.4):
    heat = colormaps["jet"](cam)[..., :3] * 255
    blended = (1 - alpha) * arr + alpha * heat
    return Image.fromarray(blended.astype("uint8"))


# ---------- Sidebar ----------
available = {k: v for k, v in MODEL_PATHS.items() if os.path.exists(v)}
if not available:
    st.error("No trained model found in the model/ folder.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    if len(available) > 1:
        model_name = st.selectbox("Model", list(available.keys()))
    else:
        model_name = next(iter(available))
        st.caption(f"Model: {model_name}")
    show_cam = st.checkbox("Show Grad-CAM heatmap", value=False)   # off by default
    if LITE_MODE:
        st.caption("Lite mode: Grad-CAM uses extra memory and may be slow.")
    st.caption(f"Temperature T = {T}")
    st.caption(f"Rejection threshold = {THRESHOLD}")
model_path = available[model_name]

# ---------- Main ----------
file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file)
    st.image(img, caption="Input image", use_container_width=True)

    with st.spinner("Analyzing..."):
        results = predict_image(img, model_path=model_path)

    label, conf = results[0]

    if not is_known(conf):
        st.error(
            "Unknown or unsupported input. This does not look like a leaf the model "
            "knows. Please upload a clear photo of a single leaf from a supported plant."
        )
        with st.expander("What the model guessed (not reliable)"):
            for name, p in results:
                pl, di = pretty(name)
                st.write(f"{pl} - {di}: {p*100:.1f}%")
        st.stop()

    plant, disease = pretty(label)
    st.subheader(f"Plant: {plant}")
    st.subheader(f"Condition: {disease}")
    st.progress(min(conf, 1.0), text=f"Calibrated confidence: {conf*100:.1f}%")
    st.info(get_advice(label))

    if show_cam:
        try:
            arr = preprocess(img)
            cam, _ = get_gradcam(model_path)(arr)
            st.image(heatmap_overlay(arr, cam),
                     caption="Grad-CAM: red areas influenced the prediction most",
                     use_container_width=True)
        except Exception as e:
            st.warning(f"Could not draw Grad-CAM heatmap: {e}")

    with st.expander("Top 3 predictions"):
        for name, p in results:
            pl, di = pretty(name)
            st.write(f"{pl} - {di}: {p*100:.1f}%")

st.caption("This tool gives an AI-based estimate, not a confirmed diagnosis. "
           "Consult an agricultural expert before treating crops.")