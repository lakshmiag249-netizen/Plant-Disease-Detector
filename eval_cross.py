import json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
from data import load_datasets, SEG_DIR
from train_robust import random_background  # see note below

PLANTDOC = Path("data/PlantDoc-Dataset/test")


def norm(n):
    n = n.lower().replace("___", " ").replace("leaf", " ")
    return re.sub(r"[^a-z0-9]", "", n)


class_names = json.load(open("model/class_names.json"))
pv_map = {norm(c): i for i, c in enumerate(class_names)}
for i, c in enumerate(class_names):          # PlantDoc names healthy leaves just "Tomato leaf"
    if c.lower().endswith("healthy"):
        pv_map[norm(c).replace("healthy", "")] = i

files, labels = [], []
for d in PLANTDOC.iterdir():
    if d.is_dir() and norm(d.name) in pv_map:
        for f in d.glob("*.*"):
            files.append(str(f)); labels.append(pv_map[norm(d.name)])
        print("matched:", d.name, "->", class_names[pv_map[norm(d.name)]])
print("PlantDoc images used:", len(files))


def load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (224, 224))


def accuracy(model, imgs, labs):
    preds = []
    for i in range(0, len(imgs), 32):
        preds.extend(np.argmax(model.predict(np.stack(imgs[i:i+32]), verbose=0), axis=1))
    return float(np.mean(np.array(preds) == np.array(labs)))


imgs = [load(f).numpy() for f in files]
for name in ["plant_model", "plant_model_robust"]:
    m = tf.keras.models.load_model(f"model/{name}.keras")
    print(name, "PlantDoc accuracy:", round(accuracy(m, imgs, labels), 4))