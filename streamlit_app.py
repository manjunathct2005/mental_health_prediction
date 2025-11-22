import streamlit as st, os, pickle, numpy as np, tensorflow as tf
from PIL import Image

st.title('Facial Expression -> Demo')

MODEL_ROOT = './models'
LE_PATH = os.path.join(MODEL_ROOT, 'label_encoder.pkl')

def find_model():
    if not os.path.isdir(MODEL_ROOT): return None, None
    subs = [d for d in os.listdir(MODEL_ROOT) if d.startswith('saved_fold_')]
    if not subs: return None, None
    subs.sort()
    model = None
    try:
        model = tf.keras.models.load_model(os.path.join(MODEL_ROOT, subs[0]))
    except Exception as e:
        st.error('Could not load model: ' + str(e))
        return None, None
    le = None
    if os.path.exists(LE_PATH):
        with open(LE_PATH, 'rb') as f: le = pickle.load(f)
    return model, le

model, le = find_model()
uploaded = st.file_uploader('Upload image', type=['jpg','jpeg','png'])
if uploaded and model is not None:
    img = Image.open(uploaded).convert('RGB')
    st.image(img, use_column_width=True)
    IMG_SIZE = model.input_shape[1]
    arr = np.array(img.resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255.0
    arr = np.expand_dims(arr,0)
    preds = model.predict(arr)[0]
    if le is not None:
        labels = le.classes_
        top = preds.argsort()[::-1][:5]
        for i in top:
            st.write(f"{labels[i]}: {preds[i]:.3f}")
    else:
        st.write(preds)
else:
    st.info('Model not found or upload an image.')
