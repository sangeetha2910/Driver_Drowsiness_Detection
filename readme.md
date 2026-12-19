# Driver Drowsiness Detection Using Eye Closure and Yawning Analysis with Deep Learning

## 1. Project Overview

Driver Drowsiness Detection is a Deep Learning-based project designed to identify signs of driver fatigue by analyzing eye closure and yawning.

The project uses Convolutional Neural Networks (CNN) and Transfer Learning with MobileNetV2 to classify eye and mouth conditions. A decision fusion mechanism combines the predictions to identify three fatigue levels.

## 2. Project Objectives

- Detect whether the driver's eyes are Open or Closed.
- Detect whether the driver is Yawning or Not Yawning.
- Classify driver fatigue into three levels.
- Compare Custom CNN and MobileNetV2 performance.
- Develop an interactive application using Streamlit.

## 3. Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- OpenCV
- MediaPipe
- NumPy
- Streamlit
- Google Colab
- Visual Studio Code

## 4. Dataset Description

The dataset contains four image classes:

| Class | Description |
|---|---|
| Closed | Eyes closed |
| Open | Eyes open |
| no_yawn | Mouth not yawning |
| yawn | Mouth yawning |

The dataset was divided into:
- Training: 70%
- Validation: 15%
- Testing: 15%

## 5. Models Developed

Six models were developed and evaluated:

1. Custom CNN - Full Face
2. MobileNetV2 - Full Face
3. MobileNetV2 - Eye Classification
4. MobileNetV2 - Mouth Classification
5. MobileNetV2 - Cropped Eye Classification
6. MobileNetV2 - Cropped Mouth Classification

## 6. Model Performance

| Model | Test Accuracy |
|---|---:|
| Custom CNN - Full Face | 65.29% |
| MobileNetV2 - Full Face | 92.18% |
| MobileNetV2 - Eye | 98.62% |
| MobileNetV2 - Mouth | 94.47% |
| MobileNetV2 - Cropped Eye | 99.54% |
| MobileNetV2 - Cropped Mouth | 99.53% |

Note: These results are from the existing random test split. They do not establish performance on completely unseen drivers.

## 7. Decision Fusion Mechanism

The eye and mouth predictions are combined to identify fatigue levels.

| Eye State | Mouth State | Fatigue Level |
|---|---|---|
| Open | No Yawn | Alert (0) |
| Open | Yawn | Mild Fatigue (1) |
| Closed | No Yawn | Severe Fatigue (2) |
| Closed | Yawn | Severe Fatigue (2) |

**Priority Rule:** Closed eyes are assigned Severe Fatigue, even when yawning is also detected.

## 8. Streamlit Application

The Streamlit application provides an interface to:

- Upload a driver face image.
- Detect facial landmarks using MediaPipe.
- Extract eye and mouth regions.
- Predict eye and mouth conditions.
- Display prediction confidence.
- Display the final fatigue classification.

## 9. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit application

```bash
streamlit run dapp.py
```

### Step 3: Upload an image

Upload a clear, front-facing image to view the classification results.

## 10. Project Limitations

- The current application analyzes individual images rather than continuous driving video.
- The sequential fatigue session is an illustrative simulation using image observations.
- The dataset may not represent all drivers, lighting conditions, and camera angles.
- Subject-wise generalization has not yet been independently validated.
- The application is an educational prototype and is not validated for real-world driving safety.

## 11. Conclusion

The project demonstrates the application of Deep Learning and Transfer Learning for driver drowsiness classification. MobileNetV2 achieved better classification performance than the Custom CNN in the experiments. Separate eye and mouth classification models were integrated using decision fusion to identify three fatigue levels.

The Streamlit application provides an interactive demonstration of the developed system.

---

**Project:** Driver Drowsiness Detection Using Eye Closure and Yawning Analysis with Deep Learning

**Application:** Streamlit

**Models:** Custom CNN and MobileNetV2

**Purpose:** Educational and academic project