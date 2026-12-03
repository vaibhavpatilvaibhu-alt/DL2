"""Evaluate on the held-out test split: accuracy, precision, recall, F1, confusion matrix."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
CLASSES = ["no_crack", "crack"]
ds = keras.utils.image_dataset_from_directory("dataset/split/test", class_names=CLASSES,
        label_mode="binary", image_size=(224, 224), batch_size=32, shuffle=False)
model = keras.models.load_model("models/crack_cnn.keras")
y_true = np.concatenate([y.numpy().ravel() for _, y in ds]).astype(int)
y_pred = (model.predict(ds).ravel() >= 0.5).astype(int)
print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))
cm = confusion_matrix(y_true, y_pred); print(cm)
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
plt.savefig("docs/confusion_matrix.png", dpi=150, bbox_inches="tight")
