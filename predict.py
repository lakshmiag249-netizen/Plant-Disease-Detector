import json
import sys
from functools import lru_cache

import numpy as np
import tensorflow as tf
from PIL import Image
from scipy.special import softmax

IMG_SIZE = (224, 224)

MODEL_PATHS = {
    "Robust (recommended)": "model/plant_model_robust.keras",
    "Baseline": "model/plant_model.keras",
}

# ---- Put YOUR values from calibrate_ood.py here ----
T = 1.8            # "Best temperature"
THRESHOLD = 0.6    # "Reject threshold on calibrated confidence"

with open("model/class_names.json") as f:
    class_names = json.load(f)


@lru_cache(maxsize=None)
def load_model(path):
    """Load each model once and reuse it."""
    return tf.keras.models.load_model(path)


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 array (224, 224, 3), values 0-255."""
    img = img.convert("RGB").resize(IMG_SIZE)
    return np.array(img, dtype="float32")


def predict_image(img: Image.Image, model_path=MODEL_PATHS["Robust (recommended)"], top_k=3):
    """Return the top-k (class_name, calibrated_probability) pairs."""
    model = load_model(model_path)
    arr = np.expand_dims(preprocess(img), axis=0)
    probs = model.predict(arr, verbose=0)[0]
    probs = softmax(np.log(probs + 1e-12) / T)      # temperature scaling
    top = probs.argsort()[::-1][:top_k]
    return [(class_names[i], float(probs[i])) for i in top]


def is_known(confidence: float) -> bool:
    """True if the calibrated confidence passes the rejection threshold."""
    return confidence >= THRESHOLD


if __name__ == "__main__":
    image = Image.open(sys.argv[1])
    results = predict_image(image)
    for name, p in results:
        print(f"{name}: {p*100:.2f}%")
    print("Accepted" if is_known(results[0][1]) else "REJECTED (unknown input)")