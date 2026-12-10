import numpy as np
import tensorflow as tf
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score
from data import load_datasets

MODEL = "model/plant_model.keras"   # run again with plant_model_robust.keras
_, val_ds, test_ds, class_names = load_datasets()
model = tf.keras.models.load_model(MODEL)


def get_probs(ds):
    P, Y = [], []
    for x, y in ds:
        P.append(model.predict(x, verbose=0)); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def nll(logits, y, T):
    p = softmax(logits / T, axis=1)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()


pv, yv = get_probs(val_ds)
pt, yt = get_probs(test_ds)
lv, lt = np.log(pv + 1e-12), np.log(pt + 1e-12)   # log-probs act as logits

T = min(np.arange(0.5, 5.01, 0.05), key=lambda t: nll(lv, yv, t))
print("Best temperature:", round(float(T), 2))
print("ECE before:", round(ece(pt, yt), 4))
print("ECE after :", round(ece(softmax(lt / T, axis=1), yt), 4))

# ---- Unknown-input detection: CIFAR-10 images as "not a plant leaf" ----
(_, _), (xc, _) = tf.keras.datasets.cifar10.load_data()
xc = tf.image.resize(xc[:1000].astype("float32"), (224, 224)).numpy()
po = model.predict(xc, batch_size=32, verbose=0)
lo = np.log(po + 1e-12)

for name, f in [("Max-softmax", lambda l: softmax(l, 1).max(1)),
                ("Energy", lambda l: logsumexp(l, axis=1))]:
    s_id, s_ood = f(lt), f(lo)
    auroc = roc_auc_score(np.r_[np.ones(len(s_id)), np.zeros(len(s_ood))],
                          np.r_[s_id, s_ood])
    print(f"{name} AUROC (leaf vs non-leaf): {auroc:.4f}")

thr = np.percentile(softmax(lt / T, 1).max(1), 5)   # keeps 95% of real leaves
print("Reject threshold on calibrated confidence:", round(float(thr), 3))