# Checkpoint 19 - Cats vs Dogs Classifier 🐱🐶

## Description
Application Streamlit pour classifier des images de chats et chiens
using VGG16 Transfer Learning (97.57% accuracy).

## Comment tester l'app

### 1. Clone le repo
git clone https://github.com/Anislassirt/checkpoint19-image-classifier.git
cd checkpoint19-image-classifier

### 2. Télécharge le modèle
Télécharge le fichier `cats_vs_dogs_vgg16.h5` depuis Google Drive :
👉 https://drive.google.com/file/d/1VzA84YEX4_SUi5EerGd7uOfF7CS8pcaF/view?usp=drive_link

Place-le dans le même dossier que `streamlit_app.py`

### 3. Installe les dépendances
pip install streamlit tensorflow pillow numpy

### 4. Lance l'app
python -m streamlit run streamlit_app.py