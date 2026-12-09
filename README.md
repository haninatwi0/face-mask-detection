# MaskVision - Face Mask Detection

MaskVision is a computer vision application that detects human faces and classifies whether each person is wearing a face mask. The project combines OpenCV face detection with a deep learning model based on MobileNetV2.

The application provides a real-time webcam interface where detected faces are highlighted and classified as **With Mask** or **Without Mask**, with their corresponding confidence percentages.

## Features

- Real-time face detection using a webcam.
- Face mask classification using a trained MobileNetV2 model.
- Visual bounding boxes around detected faces.
- Classification labels and confidence percentages.
- Live detection statistics:
  - Total faces detected.
  - Faces wearing masks.
  - Faces without masks.
- Start and stop camera controls.
- Responsive web interface.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Web application and backend |
| TensorFlow / Keras | Deep learning model |
| MobileNetV2 | Image classification architecture |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations |
| HTML, CSS, JavaScript | Frontend interface |

## How It Works

The application follows this processing pipeline:

1. The browser accesses the webcam with the user's permission.
2. JavaScript captures video frames and sends them to the Flask backend.
3. OpenCV detects faces using a Haar Cascade classifier.
4. Each detected face is extracted and preprocessed.
5. The trained MobileNetV2 model classifies each face.
6. Flask returns the predictions and confidence percentages.
7. The frontend displays bounding boxes, classification labels, and updated statistics.

## Machine Learning Model

The project uses a MobileNetV2-based binary image classification model.

The two output classes are:

- **With Mask:** The person is wearing a face mask.
- **Without Mask:** The person is not wearing a face mask.

The model receives face images resized to 224 × 224 pixels. Image preprocessing includes color conversion and preparation of the input tensor.

The trained model is saved in:

`models/face_mask_detector.keras`

## Dataset

The dataset contains two image categories:

- `with_mask/`
- `without_mask/`

The images are used to train and evaluate the binary classification model.

## Project Structure

```text
face-mask-detection/
│
├── dataset/
│   ├── with_mask/
│   └── without_mask/
│
├── models/
│   └── face_mask_detector.keras
│
├── src/
│   ├── face_detector.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   └── validate_dataset.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── camera.js
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
├── test_camera.py
├── test_environment.py
├── test_prediction.py
└── README.md
```

## Installation

### Requirements

- Python 3.10
- Git
- A webcam
- A modern web browser

### 1. Clone the repository

```bash
git clone https://github.com/haninatwi0/face-mask-detection.git
cd face-mask-detection
```

### 2. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv venv
```

### 3. Activate the environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## Running the Application

Start the Flask server:

```powershell
python app.py
```

Open the application in your browser:

**http://127.0.0.1:5000/**

Allow browser access to your webcam when prompted, then select **Start Detection**.

Use **Stop Camera** to end the webcam session.

The application runs locally on your computer.

## Training the Model

To train the model using the available dataset:

```powershell
python -m src.train
```

The trained model is saved in the `models/` directory.

## Testing

The project includes scripts for checking the environment, webcam, and model predictions.

```powershell
python test_environment.py
python test_camera.py
python test_prediction.py
```

## Privacy

The webcam is accessed through the browser with user permission. Video frames are processed by the local Flask application. The project is designed to run locally and does not require an external face-detection API.

## Project Objective

This project was developed to practice computer vision, deep learning, image preprocessing, model integration, and full-stack application development using Python.

It demonstrates how a trained image classification model can be integrated into a real-time web application.

## Author

**Hanin Atwi**

GitHub: [@haninatwi0](https://github.com/haninatwi0)

---

**MaskVision | AI-Powered Face Mask Detection | 2026**