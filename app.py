import os

import streamlit as st
from matplotlib import colormaps
from PIL import Image

from predict import (LITE_MODE, MODEL_PATHS, THRESHOLD, T, is_known,
                     load_model, predict_image, preprocess)

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="centered")

# ------------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

:root {
    --green-dark: #1b5e20;
    --green: #2e7d32;
    --green-light: #a5d6a7;
    --bg-1: #f1f8e9;
    --bg-2: #e0f2f1;
    --card: #ffffff;
    --text: #1b3a24;
    --muted: #6b8a74;
    --warn: #e65100;
}

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }

.stApp {
    background: linear-gradient(135deg, var(--bg-1) 0%, var(--bg-2) 100%);
    color: var(--text);
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2rem; max-width: 760px; }

/* hero banner */
.hero {
    background: linear-gradient(120deg, var(--green-dark), var(--green) 60%, #66bb6a);
    color: white;
    padding: 2.2rem 2rem;
    border-radius: 24px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(46, 125, 50, 0.25);
    margin-bottom: 1.5rem;
}
.hero h1 { margin: 0; font-size: 2.2rem; font-weight: 700; color: white; }
.hero p  { margin: .4rem 0 0; font-weight: 300; opacity: .95; }

/* file uploader */
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.75);
    border: 2px dashed var(--green-light);
    border-radius: 18px;
    padding: 1.2rem;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--green); }

/* buttons */
.stButton > button, [data-testid="stFileUploader"] button {
    background: var(--green);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 500;
}
.stButton > button:hover, [data-testid="stFileUploader"] button:hover {
    background: var(--green-dark);
    color: white;
}

/* uploaded image */
[data-testid="stImage"] img {
    border-radius: 18px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
}

/* result card */
.card {
    background: var(--card);
    border-radius: 22px;
    padding: 1.6rem 1.8rem;
    margin: 1.2rem 0;
    box-shadow: 0 8px 24px rgba(27, 94, 32, 0.12);
    border-left: 8px solid var(--green);
}
.card.bad { border-left-color: var(--warn); }
.card.unknown {
    border-left-color: #c62828;
    background: #fff5f5;
    box-shadow: 0 8px 24px rgba(198, 40, 40, 0.15);
}
.card.unknown .value { color: #b71c1c; }
.card .label { color: var(--muted); font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; }
.card .value { font-size: 1.6rem; font-weight: 600; margin-bottom: .6rem; color: var(--text); }

.badge {
    display: inline-block; padding: .25rem .9rem; border-radius: 999px;
    font-size: .85rem; font-weight: 500; color: white; background: var(--green);
}
.badge.bad { background: var(--warn); }
.badge.unknown { background: #c62828; }

/* confidence bar */
.bar-wrap { background: #e8f0e6; border-radius: 999px; height: 14px; overflow: hidden; margin-top: .4rem; }
.bar { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #66bb6a, var(--green)); }
.bar.bad { background: linear-gradient(90deg, #ffb74d, var(--warn)); }
.conf-text { font-size: .9rem; color: var(--muted); margin-top: .3rem; }

/* advice box */
.advice {
    background: #f1f8e9; border-radius: 14px; padding: 1rem 1.2rem;
    border: 1px solid var(--green-light); margin-top: 1rem; font-size: .95rem;
}

/* tips box (unknown result) */
.tips {
    background: #ffebee; border: 1px solid #ef9a9a; border-radius: 14px;
    padding: .9rem 1.2rem; margin-top: .8rem; font-size: .92rem; color: #7f1d1d;
}
.tips ul { margin: .3rem 0 0 1.1rem; padding: 0; }

/* treatment tabs */
.info-box {
    background: #fff8f0; border: 1px solid #ffcc80; border-radius: 14px;
    padding: 1rem 1.2rem; font-size: .95rem; line-height: 1.6; color: #3e2a10;
}
.info-box ul { margin: .3rem 0 0 1.1rem; padding: 0; }
.disclaimer { font-size: .8rem; color: var(--muted); margin-top: .6rem; }

/* sidebar */
[data-testid="stSidebar"] { background: rgba(255,255,255,0.7); backdrop-filter: blur(6px); }

/* expander */
[data-testid="stExpander"] { background: rgba(255,255,255,0.7); border-radius: 14px; border: 1px solid #d7e8d3; }

.footer { text-align:center; color: var(--muted); font-size: .8rem; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Advice and disease information
# ------------------------------------------------------------------
ADVICE = {
    "healthy": "The plant looks healthy. Keep up regular watering and monitoring.",
    "Late_blight": "Remove infected leaves, avoid overhead watering, and consider a suitable fungicide.",
    "Early_blight": "Remove affected leaves, rotate crops, and improve air circulation.",
    "Powdery_mildew": "Improve airflow, avoid wetting leaves, and use sulfur-based or neem treatments.",
    "Bacterial_spot": "Avoid working with wet plants, remove infected leaves, and use copper-based sprays.",
    "Leaf_Mold": "Reduce humidity, ventilate well, and remove infected foliage.",
    "Black_rot": "Prune infected parts and destroy them; apply a recommended fungicide.",
}

DISEASE_INFO = {
    "scab": {
        "symptoms": ["Olive-green to brown scabby spots on leaves and fruit", "Leaves may curl or drop early"],
        "treatment": ["Remove and destroy fallen infected leaves", "Apply a labelled fungicide (e.g. captan or sulfur-based) at the recommended interval"],
        "prevention": ["Prune for airflow", "Choose scab-resistant varieties", "Clean up leaf litter in autumn"],
    },
    "black_rot": {
        "symptoms": ["Brown spots with darker edges on leaves", "Shrivelled, blackened fruit (mummies)"],
        "treatment": ["Prune out infected shoots and remove mummified fruit", "Apply a labelled fungicide during wet weather"],
        "prevention": ["Keep the canopy open and dry", "Destroy infected debris away from the plants"],
    },
    "cedar": {
        "symptoms": ["Bright yellow-orange spots on the upper leaf surface"],
        "treatment": ["Apply a labelled fungicide from early spring", "Remove nearby juniper/cedar galls if practical"],
        "prevention": ["Plant resistant apple varieties", "Avoid planting near junipers"],
    },
    "cercospora": {
        "symptoms": ["Long, rectangular tan or grey lesions between leaf veins"],
        "treatment": ["Apply a labelled fungicide if infection is early and spreading", "Remove badly affected leaves"],
        "prevention": ["Rotate crops", "Bury or remove crop residue", "Use resistant hybrids"],
    },
    "common_rust": {
        "symptoms": ["Small reddish-brown pustules on both leaf surfaces"],
        "treatment": ["Apply a labelled fungicide if infection starts early", "Monitor spread across the field"],
        "prevention": ["Plant resistant hybrids", "Plant at the recommended time"],
    },
    "northern_leaf_blight": {
        "symptoms": ["Long cigar-shaped grey-green or tan lesions on leaves"],
        "treatment": ["Apply a labelled fungicide when lesions appear on upper leaves", "Remove severely infected plants in small plots"],
        "prevention": ["Rotate crops", "Till residue under", "Use resistant varieties"],
    },
    "powdery": {
        "symptoms": ["White powdery coating on leaf surfaces", "Leaves may twist, yellow or dry out"],
        "treatment": ["Spray sulfur, neem oil or potassium bicarbonate", "Remove heavily affected leaves"],
        "prevention": ["Improve airflow and sunlight", "Avoid overhead watering and excess nitrogen"],
    },
    "early_blight": {
        "symptoms": ["Brown spots with concentric rings (target-like)", "Lower, older leaves are affected first"],
        "treatment": ["Remove affected lower leaves", "Apply a labelled fungicide (e.g. copper-based or chlorothalonil)"],
        "prevention": ["Rotate crops (2-3 years)", "Mulch to stop soil splash", "Water at the base, not on leaves"],
    },
    "late_blight": {
        "symptoms": ["Large dark water-soaked patches on leaves", "White fuzzy growth underneath in humid weather", "Spreads very fast in cool, wet conditions"],
        "treatment": ["Remove and destroy infected plants quickly (do not compost)", "Apply a labelled fungicide immediately to nearby healthy plants"],
        "prevention": ["Use certified disease-free seed or tubers", "Avoid overhead watering", "Do not plant potatoes and tomatoes next to each other"],
    },
    "bacterial_spot": {
        "symptoms": ["Small dark, water-soaked spots that turn brown", "Spots may have a yellow halo"],
        "treatment": ["Remove infected leaves", "Apply copper-based bactericide as labelled", "Do not work among wet plants"],
        "prevention": ["Use disease-free seed", "Rotate crops", "Avoid overhead irrigation"],
    },
    "leaf_mold": {
        "symptoms": ["Pale yellow patches on top of leaves", "Olive-green mould underneath"],
        "treatment": ["Reduce humidity and increase ventilation", "Remove infected leaves", "Apply a labelled fungicide if severe"],
        "prevention": ["Space plants well", "Prune lower leaves", "Water in the morning"],
    },
    "septoria": {
        "symptoms": ["Many small circular spots with grey centres and dark edges"],
        "treatment": ["Remove infected lower leaves", "Apply a labelled fungicide (e.g. chlorothalonil or copper)"],
        "prevention": ["Rotate crops", "Mulch the soil", "Avoid wetting the foliage"],
    },
    "spider_mites": {
        "symptoms": ["Tiny yellow speckles on leaves", "Fine webbing underneath, leaves turn bronze and dry"],
        "treatment": ["Spray leaves (especially undersides) with water, insecticidal soap or neem oil", "Use a labelled miticide for heavy infestations"],
        "prevention": ["Keep plants well watered (mites like dry, dusty conditions)", "Encourage natural predators"],
    },
    "target_spot": {
        "symptoms": ["Brown spots with concentric rings and yellow edges"],
        "treatment": ["Remove infected leaves", "Apply a labelled fungicide"],
        "prevention": ["Improve airflow", "Rotate crops", "Avoid overhead watering"],
    },
    "yellow_leaf_curl": {
        "symptoms": ["Upward curling, yellowing leaves", "Stunted plants and poor fruit set"],
        "treatment": ["No cure: remove and destroy infected plants", "Control whiteflies (the carrier) with yellow sticky traps or a labelled insecticide"],
        "prevention": ["Use resistant varieties", "Use insect netting on seedlings", "Control weeds"],
    },
    "mosaic": {
        "symptoms": ["Mottled light and dark green patches", "Distorted, curled or stunted leaves"],
        "treatment": ["No cure: remove and destroy infected plants", "Wash hands and tools after handling"],
        "prevention": ["Use virus-free seed", "Disinfect tools", "Control aphids and weeds"],
    },
    "esca": {
        "symptoms": ["Tiger-stripe pattern on leaves (yellow/red between veins)", "Dark spots on berries"],
        "treatment": ["No reliable cure: prune out dead wood in dry weather and disinfect tools", "Seek advice from a local viticulture expert"],
        "prevention": ["Protect pruning wounds", "Avoid large pruning cuts"],
    },
    "isariopsis": {
        "symptoms": ["Irregular dark brown spots on leaves, which may drop early"],
        "treatment": ["Remove infected leaves", "Apply a labelled fungicide"],
        "prevention": ["Prune for airflow", "Remove fallen leaves"],
    },
    "haunglongbing": {
        "symptoms": ["Yellow blotchy mottling on leaves", "Small, lopsided, bitter fruit"],
        "treatment": ["No cure: report suspected cases to your local agriculture department", "Remove infected trees as advised by authorities"],
        "prevention": ["Control the Asian citrus psyllid", "Plant certified disease-free nursery stock"],
    },
        "leaf_scorch": {
        "symptoms": ["Purple-red spots that merge, leaf edges look scorched"],
        "treatment": ["Remove infected leaves", "Apply a labelled fungicide if severe"],
        "prevention": ["Use resistant varieties", "Avoid overhead watering", "Renew old beds"],
    },
}
GENERIC_INFO = {
    "symptoms": ["Check the leaf for spots, discolouration or unusual patterns"],
    "treatment": ["Remove badly affected leaves", "Ask a local agriculture officer which treatment suits your crop"],
    "prevention": ["Keep good airflow", "Water at the base of the plant", "Rotate crops each season"],
}