

# 🛰️ AeroVision AI
### Aerial Object Classification using Deep Learning

## Project Overview

AeroVision AI is a deep learning-based image classification system designed to identify aerial objects as either **Birds or Drones**.

The project implements and compares two deep learning models:
- Custom Convolutional Neural Network (CNN)
- MobileNetV2 Transfer Learning

A Streamlit web application allows users to upload images and obtain classification predictions along with confidence scores.

## Objectives

- Classify aerial images into Bird and Drone categories.
- Develop a custom CNN classification model.
- Apply transfer learning using MobileNetV2.
- Compare model performance using evaluation metrics.
- Build an interactive web application for image classification.

## Dataset

| Dataset Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1414 | 1248 | 2662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1752** | **1567** | **3319** |

## Models Implemented

### 1. Custom CNN

A convolutional neural network developed specifically for the classification task.

Architecture includes:
- Image augmentation
- Convolution layers
- Max pooling
- Fully connected layer
- Dropout
- Sigmoid output

### 2. MobileNetV2

A transfer learning model using pretrained ImageNet weights.

Architecture includes:
- MobileNetV2 feature extraction
- Frozen pretrained base
- Global Average Pooling
- Dense layer
- Dropout
- Sigmoid classification output

## Model Evaluation

Both models were evaluated on 215 test images.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 84.19% | 97.67% |
| Precision | 84.88% | 97.85% |
| Recall | 77.66% | 96.81% |
| F1 Score | 81.11% | 97.33% |

### Confusion Matrices

Rows represent actual classes and columns represent predicted classes.

**Custom CNN**

| | Bird | Drone |
|---|---:|---:|
| Bird | 108 | 13 |
| Drone | 21 | 73 |

**MobileNetV2**

| | Bird | Drone |
|---|---:|---:|
| Bird | 119 | 2 |
| Drone | 3 | 91 |

## Results

MobileNetV2 achieved **97.67% test accuracy**, outperforming the Custom CNN model at 84.19%.

MobileNetV2 correctly classified 210 out of 215 test images, making it the better-performing model in this experiment.

## Web Application

The Streamlit application provides:

- Image upload functionality
- Custom CNN and MobileNetV2 selection
- Image preview
- Bird or Drone prediction
- Prediction confidence display
- Model performance comparison dashboard
- Accuracy and evaluation metric visualization

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Scikit-learn
- Streamlit
- Pillow
- CNN
- MobileNetV2 Transfer Learning

## Project Structure

```text
Aerial_Object_Classification/
│
├── app.py
├── evaluate.py
├── README.md
│
├── models/
│   ├── custom_cnn.keras
│   └── mobilenetv2.keras
│
└── requirements.txt
```

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the application

```bash
streamlit run app.py
```

### 3. Use the application

- Upload a bird or drone image.
- Select a classification model.
- Click Analyze Image.
- View the predicted class and confidence score.

## Future Improvements

- Real-time aerial object detection
- Video-based bird and drone classification
- Integration with YOLO object detection
- Improved model generalization
- Deployment to a cloud platform

---
## Project Screenshots

### AeroVision AI – Home Page
![AeroVision AI Website](screenshots/Screenshot%202026-12-05%20155746.png)

### Bird Classification Prediction
![Bird Prediction](screenshots/Screenshot%202026-12-05%20155553.png)

### Drone Classification Prediction
![Drone Prediction](screenshots/Screenshot%202026-12-05%20163219.png)

### Model Performance Dashboard
![Model Performance Dashboard](screenshots/Screenshot%202026-12-05%20155909.png)

### Confusion Matrices
![Confusion Matrices](screenshots/Screenshot%202026-12-05%20155938.png)

## Model Downloads

The Custom CNN model exceeds GitHub's 100 MB file limit and is hosted externally.

- **MobileNetV2:** Available in the repository under `models/mobilenetv2.keras`
- **Custom CNN:** [Download custom_cnn.keras from Google Drive](https://drive.google.com/file/d/1JYKFhPCV6eZzp5cN-1y1n5I0cu4KNkGu/view?usp=sharing)

To use the Custom CNN model, download the file and place it inside the project's `models/` folder.
**AeroVision AI — Intelligent Aerial Object Classification**

