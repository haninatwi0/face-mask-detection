import os
import numpy as np
from keras.models import load_model
from src.preprocessing import preprocess_face


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "face_mask_detector.keras"
)


class MaskPredictor:

    def __init__(self):
        """
        Load the trained face mask detection model.
        """

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Trained model not found. "
                "Run src/train.py first."
            )

        self.model = load_model(MODEL_PATH)

    def predict(self, face):
        """
        Classify a face as with_mask or without_mask.

        Returns:
            Dictionary containing label and confidence.
        """

        processed_face = preprocess_face(face)

        prediction = self.model.predict(
            processed_face,
            verbose=0
        )

        # Binary sigmoid output:
        # 0 = with_mask
        # 1 = without_mask
        probability = float(prediction[0][0])

        if probability >= 0.5:
            label = "Without Mask"
            confidence = probability
        else:
            label = "With Mask"
            confidence = 1 - probability

        return {
            "label": label,
            "confidence": round(confidence * 100, 2)
        }