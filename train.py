import json
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from data import load_datasets, IMG_SIZE

EPOCHS = 1   # use 1 for a quick test, then change to 5

train_ds, val_ds, test_ds, class_names = load_datasets()
num_classes = len(class_names)
print("Classes:", num_classes)

with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)

augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
])

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = augmentation(inputs)
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = models.Model(inputs, outputs)

# Phase 1: train the new classifier head
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint("model/plant_model.keras", save_best_only=True),
]
h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# Phase 2: fine-tune the top layers
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

loss, acc = model.evaluate(test_ds)
print(f"Test accuracy: {acc:.4f}")
model.save("model/plant_model.keras")

acc_hist = h1.history["accuracy"] + h2.history["accuracy"]
val_hist = h1.history["val_accuracy"] + h2.history["val_accuracy"]
plt.plot(acc_hist, label="train acc")
plt.plot(val_hist, label="val acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
plt.savefig("model/training_curve.png")
print("Saved model/plant_model.keras")