# 🐱🐶 Cat vs Dog Image Classification (CPU-Only, Deployed)

A high-accuracy **Cat vs Dog image classifier** built using **transfer learning with MobileNetV2**.
The model is trained on a **custom dataset of 1,000 images**, runs entirely on **CPU**, and is deployed as a **web application**.

---

## 🚀 Demo
🔗 Live Demo: https://huggingface.co/spaces/niusha22/cat-dog-classifier?logs=container

---

## 🧠 Model Details
- Architecture: MobileNetV2 (pretrained on ImageNet)
- Training: Transfer learning (frozen backbone)
- Dataset: ~1,000 images (Cats & Dogs)
- Training mode: CPU-only
- Validation Accuracy: ~97%

---

## 📊 Evaluation

### Confusion Matrix
![Confusion Matrix](screenshots/confusion-matrix.png)

### Classification Report
- Precision: ~97%
- Recall: ~97%
- F1-score: ~97%

---

## 🖥️ Tech Stack
- Python
- TensorFlow / Keras
- FastAPI
- HTML / CSS / JavaScript

---

## 📁 Project Structure
cat&dog/
├── backend/
│ ├── app.py
│ └── model/
│ └── cat_dog_mobilenet_cpu.h5
├── frontend/
│ └── index.html
├── src/
│ ├── train.py
│ └── evaluate.py
├── requirements.txt
└── README.md
