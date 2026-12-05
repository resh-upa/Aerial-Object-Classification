
import tensorflow as tf
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

DATASET_PATH = Path(r"E:\internship\Aerial Project\test-20261204T154224Z-1-001")

test_path = DATASET_PATH / "test"

test_data = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

print("Class names:", test_data.class_names)

models = {
    "Custom CNN": "models/custom_cnn.keras",
    "MobileNetV2": "models/mobilenetv2.keras"
}

for name, path in models.items():

    print("\nEvaluating:", name)

    model = tf.keras.models.load_model(path)

    y_true = np.concatenate([labels.numpy() for images, labels in test_data])

    predictions = model.predict(test_data)

    y_pred = (predictions.flatten() >= 0.5).astype(int)

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print(classification_report(y_true, y_pred, target_names=test_data.class_names))
