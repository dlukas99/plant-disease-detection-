import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json

# Postavke stranice
st.set_page_config(page_title="Detekcija bolesti biljaka", layout="centered")

st.title("🌿 Detekcija bolesti biljaka")
st.write("Učitajte sliku lista kako biste dobili dijagnozu i vjerojatnost.")

# 1. Učitavanje modela i labela
@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model('model_biljke_final.h5')
    with open('labels.json', 'r') as f:
        labels = json.load(f)
    return model, labels

model, labels = load_resources()

# 2. Upload slike
file = st.file_uploader("Odaberite sliku...", type=["jpg", "jpeg", "png"])

if file:
    # Prikaz slike
    image = Image.open(file)
    st.image(image, caption="Učitana slika", use_container_width=True)
    
    # Predobrada slike za model
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predviđanje
    if st.button("Analiziraj"):
        prediction = model.predict(img_array)
        result_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        disease = labels[str(result_index)]
        
        # Prikaz rezultata
        st.success(f"Dijagnoza: **{disease}**")
        st.info(f"Vjerojatnost: **{confidence:.2f}%**")