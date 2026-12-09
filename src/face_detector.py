import cv2
class FaceDetector:

    def __init__(self):
        """
        Initialize OpenCV Haar Cascade face detector.
        """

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
        """
        Detect faces in an OpenCV frame.

        Args:
            frame: Input image in BGR format.

        Returns:
            List of face coordinates (x, y, width, height).
        """

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        return faces