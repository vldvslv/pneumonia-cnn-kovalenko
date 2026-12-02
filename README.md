# Pneumonia Classification Using Chest X-ray Images (Customized CNN)

Vladyslav Kovalenko, UID 48995

Design, training, evaluation and deployment of a customized convolutional neural network that classifies chest X-ray images as **Normal** or **Pneumonia** using a limited dataset.

- **Live application (Hugging Face Space):** https://huggingface.co/spaces/vldvslv/pneumonia-cnn-kovalenko
- **Colab notebook:** https://colab.research.google.com/drive/1C55UeK7mZUalgtsMQVNgj77UJFHgvj8L

## Repository contents

| Path | Content |
|---|---|
| `Pneumonia_CNN_Kovalenko_48995.ipynb` | Notebook with outputs: dataset loading, preprocessing, augmentation, CNN, training, evaluation, model saving, timing, Gradio interface |
| `pneumonia_cnn.keras` | Trained model (Keras format) |
| `web_app/` | Deployed web application (static Hugging Face Space, TensorFlow.js): `index.html`, `app.js`, `style.css`, `manifest.json` + `weights.bin` (exported weights), `tf.min.js` |
| `gradio_app/` | Gradio version of the interface (`app.py`, `requirements.txt`), the same interface that was tested in Colab |
| `deployment_attempt_gradio_paid.png` | Screenshot of the Hugging Face "Create a new Space" page: Gradio SDK requires a paid plan, Static is free |
| `test_images/` | Four test-set images (not used in training) with the notebook probabilities in `expected.json`, used to check the deployed app |

## Data

Kaggle Chest X-ray Pneumonia dataset (paultimothymooney/chest-xray-pneumonia). Limited balanced subset: one random image per patient, 200 patients per class, 400 images in total. Stratified split 70 / 15 / 15 = 280 / 60 / 60 images, made before augmentation; no patient appears in more than one split. Augmentation (small rotation, shift, zoom, contrast) is applied only to the training set.

## Model

Input 128 × 128 × 1 (grayscale, pixels / 255). Four blocks Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2 with 32, 64, 128, 128 filters, then Flatten → Dropout 0.5 → Dense 128 (ReLU) → Dropout 0.3 → Dense 1 (Sigmoid). 1,290,145 parameters, trained from scratch with Adam (learning rate 0.001), binary cross-entropy, batch size 16, EarlyStopping and ReduceLROnPlateau.

## Results (independent test set, 60 images, Pneumonia = positive class)

| Metric | Value |
|---|---|
| Accuracy | 0.9333 |
| Precision | 0.8824 |
| Recall / Sensitivity | 1.0000 |
| Specificity | 0.8667 |
| F1-score | 0.9375 |
| Confusion matrix | TP 30, TN 26, FP 4, FN 0 |
| Training time (T4 GPU) | 45.5 s, 30 epochs (best epoch 20) |
| Model size | 14.84 MB `.keras` (weights only: 4.92 MB) |
| Inference time per image | 16.49 ms (T4 GPU), 32.51 ms (Colab CPU) |

## Deployment

The Hugging Face page for creating a Space marks Gradio as "Paid" ("Gradio and Docker Spaces require a paid plan. Static Spaces stay free for everyone", see `deployment_attempt_gradio_paid.png`), so the public application is a free static Space. It rebuilds the same architecture in TensorFlow.js, loads the trained weights and applies the same preprocessing steps, so the model runs in the browser. On the four test images the deployed app gives the same classes as the notebook, with probabilities equal to within 0.0025 (small differences come from how the browser decodes JPEG files).

## Disclaimer

For academic and research use only. The model is not clinically validated and must not be used to diagnose, treat or guide medical decisions.
