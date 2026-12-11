# 🌿 Plant Disease Detector

Background-robust and uncertainty-aware plant disease detection using
MobileNetV2 transfer learning on the PlantVillage dataset, with a Streamlit web app.

## Features
- Detects 38 plant disease classes from a leaf photo
- Background-robust training (segmented leaves on random backgrounds)
- Temperature-scaled (calibrated) confidence
- Rejects unknown or low-confidence inputs
- Grad-CAM heatmap showing where the model looked

## Project structure
| File | Purpose |
|---|---|
| `data.py` | Loads and splits the dataset |
| `model_def.py` | Model architecture |
| `train.py` | Trains the baseline model |
| `train_robust.py` | Trains the background-robust model |
| `eval_cross.py` | Cross-domain evaluation |
| `calibrate_ood.py` | Calibration and unknown-input detection |
| `gradcam.py` | Grad-CAM heatmaps |
| `predict.py` | Prediction logic |
| `app.py` | Streamlit web app |

## Setup
```bash
git clone https://github.com/lakshmiag249-netizen/Plant-Disease-Detector.git
cd Plant-Disease-Detector
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
```

## Dataset
Download the PlantVillage dataset from Kaggle (abdallahalidev/plantvillage-dataset)
and extract it to `data/plantvillage dataset/` (the `color` and `segmented` folders).

## Train
```bash
python train.py
python train_robust.py
```

## Run the app
```bash
streamlit run app.py
```

## Results
| Model | PV color test | PV random-bg test | PlantDoc | Own photos |
|---|---|---|---|---|
| Baseline | | | | |
| Robust | | | | |

## Limitations
- Trained on lab-style images; accuracy drops on field photos
- Covers only 14 plants / 38 classes
- Not a replacement for expert diagnosis

## Acknowledgements
PlantVillage dataset (Hughes & Salathé), MobileNetV2 (Sandler et al.).