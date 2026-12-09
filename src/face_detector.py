
import cv2


class FaceDetector:

    def __init__(self):
        """Initialize OpenCV Haar Cascade face detector."""

        cascade_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        self.detector = cv2.CascadeClassifier(cascade_path)

        if self.detector.empty():
            raise RuntimeError(
                "Could not load Haar Cascade face detector."
            )

    def detect_faces(self, frame):
        """Detect faces while filtering small false detections."""

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Set minimum face size relative to image resolution
        min_face_size = int(
            min(frame.shape[0], frame.shape[1]) * 0.12
        )

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(min_face_size, min_face_size)
        )

        return faces