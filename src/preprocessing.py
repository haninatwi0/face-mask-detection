import cv2
import numpy as np

IMAGE_SIZE = (224, 224)


def preprocess_face(face):
    """
    Prepare an OpenCV BGR face image for model prediction.
    The model performs normalization internally.
    """

    if face is None or face.size == 0:
        raise ValueError("Invalid or empty face image.")

    # Convert OpenCV BGR to RGB
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    # Resize to the model input dimensions
    face = cv2.resize(face, IMAGE_SIZE)

    # Keep pixel values in the 0-255 range.
    face = np.asarray(face, dtype=np.float32)

    # Add batch dimension: (1, 224, 224, 3)
    face = np.expand_dims(face, axis=0)

    return face