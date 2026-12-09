import base64
import cv2
import numpy as np

from flask import Flask, render_template, request, jsonify

from src.face_detector import FaceDetector
from src.predict import MaskPredictor


app = Flask(__name__)

face_detector = FaceDetector()

# Load model only when the first prediction is requested.
predictor = None


def get_predictor():
    global predictor

    if predictor is None:
        predictor = MaskPredictor()

    return predictor


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({
                "error": "No image received"
            }), 400

        image_data = data["image"]

        # Remove base64 header
        image_data = image_data.split(",")[-1]

        image_bytes = base64.b64decode(
            image_data
        )

        # Convert bytes into OpenCV image
        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return jsonify({
                "error": "Invalid image"
            }), 400

        # Detect faces
        faces = face_detector.detect_faces(frame)

        model = get_predictor()

        results = []

        masked_count = 0
        unmasked_count = 0

        for (x, y, w, h) in faces:

            face = frame[
                y:y+h,
                x:x+w
            ]

            if face.size == 0:
                continue

            # Predict mask status
            prediction = model.predict(face)

            label = prediction["label"]
            confidence = prediction["confidence"]

            if label == "With Mask":
                masked_count += 1
            else:
                unmasked_count += 1

            results.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "label": label,
                "confidence": confidence
            })

        return jsonify({

            "faces": results,

            "total_faces": len(results),

            "masked": masked_count,

            "unmasked": unmasked_count,

            "frame_width": int(frame.shape[1]),

            "frame_height": int(frame.shape[0])

        })

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
