import streamlit as st
import cv2
import numpy as np
from PIL import Image

from src.predict import MaskPredictor
from src.face_detector import FaceDetector


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="wide"
)


# --------------------------------------------------
# Custom styling
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f7f3e9;
    }

    h1, h2, h3 {
        color: #355f52;
    }

    .subtitle {
        color: #64756c;
        font-size: 17px;
    }

    .result-box {
        background-color: #e9f5ee;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Load model and detector once
# --------------------------------------------------

@st.cache_resource
def load_detection_system():
    predictor = MaskPredictor()
    detector = FaceDetector()
    return predictor, detector


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("Face Mask Detection System")

st.markdown(
    '<p class="subtitle">Real-time face detection and '
    'mask classification using computer vision and deep learning.</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# Load detection system
# --------------------------------------------------

try:
    predictor, detector = load_detection_system()
    st.success("Detection model loaded successfully.")
except Exception as error:
    st.error(f"Could not load the detection system: {error}")
    st.stop()


# --------------------------------------------------
# Image upload
# --------------------------------------------------

st.subheader("Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image containing one or more faces",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    # Convert RGB image to OpenCV BGR
    frame = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Detect faces
    faces = detector.detect_faces(frame)
    st.write("Detected face coordinates:", faces.tolist())
    result_frame = frame.copy()

    with_mask_count = 0
    without_mask_count = 0

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        result = predictor.predict(face)

        label = result["label"]
        confidence = result["confidence"]

        if label == "With Mask":
            with_mask_count += 1
            color = (92, 142, 125)
        else:
            without_mask_count += 1
            color = (60, 80, 210)

        # Draw bounding box
        cv2.rectangle(
            result_frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        text = f"{label}: {confidence:.1f}%"

        cv2.putText(
            result_frame,
            text,
            (x, max(y-10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

    # Convert result back to RGB
    result_rgb = cv2.cvtColor(
        result_frame,
        cv2.COLOR_BGR2RGB
    )

    st.subheader("Detection Results")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image_array,
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.image(
            result_rgb,
            caption="Processed Image",
            use_container_width=True
        )

    st.divider()

    # Statistics
    st.subheader("Detection Statistics")

    total_faces = len(faces)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Faces", total_faces)
    col2.metric("With Mask", with_mask_count)
    col3.metric("Without Mask", without_mask_count)

    if total_faces == 0:
        st.warning("No faces were detected in this image.")


else:
    st.info("Upload an image to start face mask detection.")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Face Mask Detection | Python | TensorFlow | "
    "MobileNetV2 | OpenCV | Streamlit"
)