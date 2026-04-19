import streamlit as st
import tensorflow as tf
from tensorflow.keras import applications
from PIL import Image
import numpy as np

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cats_vs_dogs_vgg16.h5")

model = load_model()

st.title("🐱 vs 🐶 Cats vs Dogs Classifier")
st.write("Upload une image pour savoir si c'est un chat ou un chien !")

uploaded_file = st.file_uploader("Choisis une image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image uploadée", use_column_width=True)

    img = image.resize((150, 150))
    img_array = np.array(img, dtype=np.float32)
    img_array = applications.vgg16.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "🐶 Chien"
        confidence = prediction
    else:
        label = "🐱 Chat"
        confidence = 1 - prediction

    st.markdown(f"## Résultat : {label}")
    st.write(f"Confiance : **{confidence:.1%}**")

    st.bar_chart({"Chat 🐱": float(1 - prediction), "Chien 🐶": float(prediction)})