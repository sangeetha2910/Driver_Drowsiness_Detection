
# ==========================================================
# 1. IMPORT LIBRARIES
# ==========================================================

import os
import streamlit as st
import tensorflow as tf
import numpy as np
import mediapipe as mp
import cv2

from PIL import Image


# ==========================================================
# 2. PROJECT PATHS
# ==========================================================

# INFO: Get the folder where this Python file is located
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# INFO: Define the Models folder
MODEL_DIR = os.path.join(PROJECT_DIR, "Models")

# INFO: Define trained model paths
EYE_MODEL_PATH = os.path.join(
    MODEL_DIR, "eye_cropped_mobilenetv2.keras"
)

MOUTH_MODEL_PATH = os.path.join(
    MODEL_DIR, "mouth_cropped_mobilenetv2.keras"
)

# INFO: Define MediaPipe model path
LANDMARKER_PATH = os.path.join(
    PROJECT_DIR, "face_landmarker.task"
)


# ==========================================================
# 3. STREAMLIT PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Driver Drowsiness Detection System")

st.write(
    "Analyze eye closure and yawning using Deep Learning "
    "and Transfer Learning."
)

st.info(
    "Educational prototype only. This application is not "
    "validated for real-world driving safety."
)


# ==========================================================
# 4. CHECK REQUIRED FILES
# ==========================================================

required_files = [
    EYE_MODEL_PATH,
    MOUTH_MODEL_PATH,
    LANDMARKER_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Required project files are missing:")

    for path in missing_files:
        st.write(path)

    st.stop()


# ==========================================================
# 5. LOAD TRAINED MODELS
# ==========================================================

@st.cache_resource
def load_models():

    # INFO: Load the trained eye classification model
    eye_model = tf.keras.models.load_model(
        EYE_MODEL_PATH,
        compile=False
    )

    # INFO: Load the trained mouth classification model
    mouth_model = tf.keras.models.load_model(
        MOUTH_MODEL_PATH,
        compile=False
    )

    return eye_model, mouth_model


try:
    eye_model, mouth_model = load_models()

    st.success("Both trained models loaded successfully.")

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================================
# 6. INITIALIZE MEDIAPIPE FACE LANDMARKER
# ==========================================================

@st.cache_resource
def load_face_landmarker():

    BaseOptions = mp.tasks.BaseOptions

    FaceLandmarker = mp.tasks.vision.FaceLandmarker

    FaceLandmarkerOptions = (
        mp.tasks.vision.FaceLandmarkerOptions
    )

    VisionRunningMode = mp.tasks.vision.RunningMode

    # INFO: Configure face landmark detection
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=LANDMARKER_PATH
        ),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1
    )

    return FaceLandmarker.create_from_options(options)


try:
    face_landmarker = load_face_landmarker()

except Exception as error:
    st.error(f"Face detector initialization failed: {error}")
    st.stop()


# ==========================================================
# 7. CROP FACE REGIONS
# ==========================================================

def crop_region(image, landmarks, indices, padding=10):

    height, width = image.shape[:2]

    # INFO: Convert normalized landmarks into pixel coordinates
    x_coordinates = [
        int(landmarks[index].x * width)
        for index in indices
    ]

    y_coordinates = [
        int(landmarks[index].y * height)
        for index in indices
    ]

    # INFO: Find region boundaries
    x_min = max(0, min(x_coordinates) - padding)
    x_max = min(width, max(x_coordinates) + padding)

    y_min = max(0, min(y_coordinates) - padding)
    y_max = min(height, max(y_coordinates) + padding)

    if x_max <= x_min or y_max <= y_min:
        return None

    crop = image[y_min:y_max, x_min:x_max]

    if crop.size == 0:
        return None

    # INFO: Resize the crop to the model input size
    crop = cv2.resize(
        crop,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    return crop


def extract_face_regions(image):

    # INFO: Convert BGR image into RGB format
    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # INFO: Prepare image for MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    # INFO: Detect facial landmarks
    results = face_landmarker.detect(mp_image)

    if not results.face_landmarks:
        return None, None, None, None

    landmarks = results.face_landmarks[0]

    # INFO: Left eye landmark points
    left_eye_indices = [
        33, 133, 160, 159, 158, 157, 173
    ]

    # INFO: Right eye landmark points
    right_eye_indices = [
        362, 263, 387, 386, 385, 384, 398
    ]

    # INFO: Mouth landmark points
    mouth_indices = [
        61, 146, 91, 181, 84,
        314, 405, 321, 375, 291,
        308, 78, 95
    ]

    # INFO: Extract left eye
    left_eye = crop_region(
        rgb_image,
        landmarks,
        left_eye_indices,
        padding=20
    )

    # INFO: Extract right eye
    right_eye = crop_region(
        rgb_image,
        landmarks,
        right_eye_indices,
        padding=20
    )

    # INFO: Extract mouth
    mouth = crop_region(
        rgb_image,
        landmarks,
        mouth_indices,
        padding=15
    )

    return left_eye, right_eye, mouth, rgb_image


# ==========================================================
# 8. MODEL PREDICTION FUNCTIONS
# ==========================================================

def predict_eye(image):

    # INFO: Prepare eye image for prediction
    image = np.expand_dims(
        image.astype("float32"),
        axis=0
    )

    probability = float(
        np.asarray(
            eye_model.predict(image, verbose=0)
        ).squeeze()
    )

    # INFO: Model output: 0 = Closed, 1 = Open
    prediction = 1 if probability >= 0.5 else 0

    confidence = (
        probability if prediction == 1
        else 1 - probability
    ) * 100

    return prediction, confidence, probability


def predict_mouth(image):

    # INFO: Prepare mouth image for prediction
    image = np.expand_dims(
        image.astype("float32"),
        axis=0
    )

    probability = float(
        np.asarray(
            mouth_model.predict(image, verbose=0)
        ).squeeze()
    )

    # INFO: Model output: 0 = No Yawn, 1 = Yawn
    prediction = 1 if probability >= 0.5 else 0

    confidence = (
        probability if prediction == 1
        else 1 - probability
    ) * 100

    return prediction, confidence, probability


# ==========================================================
# 9. FATIGUE DECISION FUSION
# ==========================================================

def fatigue_decision(eye_prediction, mouth_prediction):

    # INFO: Closed eyes have the highest priority
    if eye_prediction == 0:
        return 2, "Severe Fatigue"

    # INFO: Yawning indicates mild fatigue when eyes are open
    elif mouth_prediction == 1:
        return 1, "Mild Fatigue"

    # INFO: Open eyes and no yawning indicate alert state
    else:
        return 0, "Alert"


# ==========================================================
# 10. IMAGE INPUT - UPLOAD OR WEBCAM
# ==========================================================

st.divider()

st.subheader("Choose Image Input")

col1, col2 = st.columns(2)

with col1:

    # INFO: Allow the user to upload an image
    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"]
    )

with col2:

    # INFO: Allow the user to capture a webcam photo
    camera_photo = st.camera_input(
        "Capture using Webcam"
    )

# INFO: Select the available image source
image_source = (
    camera_photo
    if camera_photo is not None
    else uploaded_file
)


# ==========================================================
# 11. IMAGE PROCESSING
# ==========================================================

if image_source is not None:

    try:

        # INFO: Reset image file position
        image_source.seek(0)

        # INFO: Read uploaded or captured image
        pil_image = Image.open(image_source).convert("RGB")

        # INFO: Convert PIL image into NumPy array
        image_array = np.array(pil_image)

        # INFO: Convert RGB image into BGR for OpenCV
        image_bgr = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Selected Driver Image")

        st.image(
            pil_image,
            caption="Original Driver Image",
            use_container_width=True
        )

        # INFO: Extract eye and mouth regions
        left_eye, right_eye, mouth, face_image = (
            extract_face_regions(image_bgr)
        )

        # INFO: Check whether all facial regions were detected
        if (
            left_eye is None
            or right_eye is None
            or mouth is None
        ):

            st.error(
                "Unable to detect all required facial regions. "
                "Please use a clear, front-facing face image."
            )

            st.stop()

        # ==================================================
        # 12. DISPLAY CROPPED REGIONS
        # ==================================================

        st.divider()

        st.subheader("Detected Facial Regions")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                left_eye,
                caption="Left Eye",
                use_container_width=True
            )

        with col2:
            st.image(
                right_eye,
                caption="Right Eye",
                use_container_width=True
            )

        with col3:
            st.image(
                mouth,
                caption="Mouth",
                use_container_width=True
            )

        # ==================================================
        # 13. EYE PREDICTION
        # ==================================================

        left_prediction, left_confidence, left_probability = (
            predict_eye(left_eye)
        )

        right_prediction, right_confidence, right_probability = (
            predict_eye(right_eye)
        )

        # INFO: Combine left and right eye probabilities
        eye_probability = (
            left_probability + right_probability
        ) / 2

        eye_prediction = (
            1 if eye_probability >= 0.5 else 0
        )

        eye_confidence = (
            eye_probability if eye_prediction == 1
            else 1 - eye_probability
        ) * 100

        eye_status = (
            "Open" if eye_prediction == 1
            else "Closed"
        )

        # ==================================================
        # 14. MOUTH PREDICTION
        # ==================================================

        (
            mouth_prediction,
            mouth_confidence,
            mouth_probability
        ) = predict_mouth(mouth)

        mouth_status = (
            "Yawn" if mouth_prediction == 1
            else "No Yawn"
        )

        # ==================================================
        # 15. FATIGUE LEVEL
        # ==================================================

        fatigue_level, fatigue_status = fatigue_decision(
            eye_prediction,
            mouth_prediction
        )

        # ==================================================
        # 16. DISPLAY PREDICTIONS
        # ==================================================

        st.divider()

        st.subheader("Classification Results")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Eye Classification")

            st.metric(
                "Eye State",
                eye_status
            )

            st.write(
                f"Confidence: {eye_confidence:.2f}%"
            )

            st.progress(
                int(np.clip(eye_confidence, 0, 100))
            )

            st.caption(
                f"Left eye: "
                f"{'Open' if left_prediction == 1 else 'Closed'} "
                f"({left_confidence:.2f}%)"
            )

            st.caption(
                f"Right eye: "
                f"{'Open' if right_prediction == 1 else 'Closed'} "
                f"({right_confidence:.2f}%)"
            )

        with col2:

            st.markdown("### Mouth Classification")

            st.metric(
                "Mouth State",
                mouth_status
            )

            st.write(
                f"Confidence: {mouth_confidence:.2f}%"
            )

            st.progress(
                int(np.clip(mouth_confidence, 0, 100))
            )

        # ==================================================
        # 17. FINAL FATIGUE RESULT
        # ==================================================

        st.divider()

        st.subheader("Final Fatigue Assessment")

        st.metric(
            "Fatigue Level",
            fatigue_level
        )

        if fatigue_level == 0:

            st.success(
                "🟢 ALERT - Driver appears alert "
                "based on this image."
            )

        elif fatigue_level == 1:

            st.warning(
                "🟡 MILD FATIGUE - Yawning detected."
            )

        else:

            st.error(
                "🔴 SEVERE FATIGUE - Closed eyes detected."
            )

        # ==================================================
        # 18. DECISION SUMMARY
        # ==================================================

        st.subheader("Decision Summary")

        st.write(f"Eye State: **{eye_status}**")

        st.write(f"Mouth State: **{mouth_status}**")

        st.write(f"Fatigue Status: **{fatigue_status}**")

        st.info(
            "This application performs single-image prediction, "
            "not continuous driver monitoring. A single image "
            "cannot establish whether a driver is actually fatigued."
        )

    except Exception as error:

        st.error(
            f"An error occurred during image processing: {error}"
        )


# ==========================================================
# 19. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Driver Drowsiness Detection | "
    "TensorFlow | MobileNetV2 | MediaPipe | Streamlit"
)
