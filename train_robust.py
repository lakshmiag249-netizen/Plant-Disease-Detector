import json
import tensorflow as tf
from data import load_datasets, SEG_DIR
from model_def import build_model

EPOCHS = 5


def random_background(images):
    b = tf.shape(images)[0]
    mask = tf.cast(tf.reduce_max(images, axis=-1, keepdims=True) > 20, tf.float32)
    base_color = tf.random.uniform([b, 1, 1, 3], 0, 255)
    noise = tf.random.normal(tf.shape(images), 0, 25)
    bg = tf.clip_by_value(base_color + noise, 0, 255)
    return images * mask + bg * (1 - mask)


train_ds, val_ds, test_ds, class_names = load_datasets(SEG_DIR)
aug = lambda x, y: (random_background(x), y)
train_ds = train_ds.map(aug).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(aug).prefetch(tf.data.AUTOTUNE)

with open("model/class_names_seg.json", "w") as f:
    json.dump(class_names, f)

model, base = build_model(len(class_names))
cb = [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]

model.compile(tf.keras.optimizers.Adam(1e-3),
              "sparse_categorical_crossentropy", ["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cb)

base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5),
              "sparse_categorical_crossentropy", ["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cb)

model.save("model/plant_model_robust.keras")