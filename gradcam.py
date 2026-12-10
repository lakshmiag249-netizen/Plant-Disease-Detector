import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


def make_gradcam_fn(model):
    base = next(l for l in model.layers if "mobilenet" in l.name.lower())
    conv_model = tf.keras.Model(base.input, base.get_layer("out_relu").output)
    gap, dense = model.layers[-3], model.layers[-1]

    def gradcam(img):                       # img: (224,224,3) float 0-255
        x = tf.convert_to_tensor(img[None] / 127.5 - 1.0, tf.float32)
        with tf.GradientTape() as tape:
            conv = conv_model(x)
            tape.watch(conv)
            preds = dense(gap(conv))
            idx = tf.argmax(preds[0])
            score = preds[:, idx]
        grads = tape.gradient(score, conv)
        w = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0]
        cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
        cam = tf.image.resize(cam[..., None], (224, 224)).numpy()[..., 0]
        return cam, int(idx)

    return gradcam


def focus_score(cam, leaf_mask, thr=0.5):
    """Fraction of strongly-activated pixels that fall on the leaf."""
    hot = cam > thr
    return float((hot & leaf_mask).sum() / max(hot.sum(), 1))


def overlay(img, cam, path):
    plt.imshow(img.astype("uint8")); plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.axis("off"); plt.savefig(path, bbox_inches="tight"); plt.close()