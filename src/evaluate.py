import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "val")
MODEL_PATH = os.path.join(BASE_DIR, "backend", "model", "cat_dog_mobilenet_cpu.h5")

IMG_SIZE = (128, 128)
BATCH_SIZE = 16

# =========================
# Load model
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

# =========================
# Load validation data
# =========================
datagen = ImageDataGenerator(rescale=1./255)

val_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# =========================
# Predictions
# =========================
pred_probs = model.predict(val_data)
y_pred = (pred_probs > 0.5).astype(int).ravel()
y_true = val_data.classes

# =========================
# Classification report
# =========================
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=["Cat", "Dog"]))

# =========================
# Confusion Matrix
# =========================
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cat", "Dog"]
)

disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Cat vs Dog")
plt.show()
