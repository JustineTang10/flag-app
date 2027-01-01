import streamlit as st
import os
from dotenv import load_dotenv
from huggingface_hub import login
from PIL import Image, ImageOps
import torch
import pandas as pd
import numpy as np
from transformers import AutoProcessor, SiglipVisionModel
import joblib

load_dotenv()
login(os.getenv("HF_TOKEN"))

# change to google/siglip-so400m-patch14-384 eventually
model_id = "google/siglip-base-patch16-224"
processor = AutoProcessor.from_pretrained(model_id)
model = SiglipVisionModel.from_pretrained(model_id)
model.eval()

def load(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    s = max(im.size)
    return ImageOps.pad(im, (s, s), color=(128, 128, 128))

@torch.no_grad()
def embed(path):
    inputs = processor(images=load(path), return_tensors="pt")
    v = model(**inputs).pooler_output
    return torch.nn.functional.normalize(v, dim=-1).numpy()

st.title("Flag Locator")
st.write(
    "Upload a flag, whether real-life or a proposed design, and see the model's guess as to where in the world it is most likely from."
)

uploaded_file = st.file_uploader("Upload a flag", type=["jpg", "jpeg", "png"])

final_model = dict(clf=joblib.load("model/clf.joblib"),
                   cells=np.load("model/cells.npy"),
                   X=np.load("model/X.npy"),
                   xyz=np.load("model/xyz.npy"))

def predict_xyz(m, X_new, k=5, temp=0.05):
    out = []
    for x, cell in zip(X_new, m["clf"].predict(X_new)):
        idx = np.where(m["cells"] == cell)[0]
        sim = m["X"][idx] @ x
        top = np.argsort(-sim)[:k]  # most similar flags in that cell
        w = np.exp((sim[top] - sim[top].max()) / temp)
        p = (w[:, None] * m["xyz"][idx[top]]).sum(0)
        out.append(p / np.linalg.norm(p))
    return np.array(out)

def predict(x, k=5):
    """x: one L2-normalized embedding. Returns (lat, lon) in degrees."""
    p = predict_xyz(final_model, x, k=k)[0]
    return np.degrees(np.arcsin(p[2])), np.degrees(np.arctan2(p[1], p[0]))

def predict_image(path):
    x = embed(path)
    return predict(x)

if uploaded_file is not None:
    coordinates = predict_image(uploaded_file)
    coordinates_dict = {'lat': [coordinates[0]], 'lon': [coordinates[1]]}
    st.map(coordinates_dict, zoom=4, size=10000, color="#0026ff")