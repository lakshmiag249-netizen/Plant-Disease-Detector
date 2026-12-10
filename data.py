from pathlib import Path
import tensorflow as tf

DATA_DIR = Path("data/plantvillage dataset/color")
SEG_DIR = Path("data/plantvillage dataset/segmented")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def load_datasets(data_dir=DATA_DIR):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="training",
        seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE)
    val_full = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=0.2, subset="validation",
        seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE)
    class_names = train_ds.class_names
    n = tf.data.experimental.cardinality(val_full).numpy()
    test_ds = val_full.take(n // 2)
    val_ds = val_full.skip(n // 2)
    A = tf.data.AUTOTUNE
    return train_ds.prefetch(A), val_ds.prefetch(A), test_ds.prefetch(A), class_names