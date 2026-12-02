import os

import gradio as gr
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 128
GRAY = np.array([0.2989, 0.587, 0.114], dtype=np.float32)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = next(p for p in (os.path.join(HERE, 'pneumonia_cnn.keras'), os.path.join(HERE, '..', 'pneumonia_cnn.keras')) if os.path.exists(p))
model = keras.models.load_model(MODEL_PATH)

DISCLAIMER = ('This application is for academic and research use only. It is not a medical diagnostic tool, '
              'is not clinically validated and must not be used to diagnose, treat or guide medical decisions.')


def load_image(path):
    rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
    gray = (rgb @ GRAY)[..., None]
    x = tf.image.resize(gray, (IMG_SIZE, IMG_SIZE), method='bilinear', antialias=False)
    return (x.numpy() / 255.0).astype(np.float32)


def predict(image_path):
    if image_path is None:
        return 'Please upload a chest X-ray image.', {}
    p = float(model.predict(load_image(image_path)[None], verbose=0)[0, 0])
    label = 'Pneumonia' if p >= 0.5 else 'Normal'
    return f'Prediction: {label}', {'Normal': 1 - p, 'Pneumonia': p}


with gr.Blocks(title='Pneumonia Classification (Customized CNN)') as demo:
    gr.Markdown('# Pneumonia Classification Using Chest X-ray Images\n'
                'Upload a chest X-ray (JPG, JPEG or PNG). A customized CNN trained from scratch predicts **Normal** or **Pneumonia**.')
    with gr.Row():
        image = gr.Image(type='filepath', label='Chest X-ray (preview)', sources=['upload'])
        with gr.Column():
            verdict = gr.Markdown('Prediction: -')
            probs = gr.Label(num_top_classes=2, label='Class probabilities')
    with gr.Row():
        classify_btn = gr.Button('Classify Image', variant='primary')
        clear_btn = gr.ClearButton([image, verdict, probs], value='Clear')
    gr.Markdown(f'**Disclaimer:** {DISCLAIMER}')
    classify_btn.click(predict, inputs=image, outputs=[verdict, probs])

if __name__ == '__main__':
    demo.launch()
