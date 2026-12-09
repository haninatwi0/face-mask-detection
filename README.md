# Face Mask Detection System

A real-time face mask detection application developed using Python, TensorFlow, OpenCV, and Flask. The system uses a deep learning model based on MobileNetV2 to detect faces and classify whether they are wearing a face mask.

The application integrates computer vision, deep learning, and web development to provide real-time detection through a webcam.

## Project Overview

The system captures video frames from a webcam, detects faces, and classifies each detected face into one of two categories:

- **With Mask:** A face wearing a mask.
- **Without Mask:** A face without a mask.

Detection results are displayed directly on the video feed, with bounding boxes, classification labels, and confidence scores.

## Features

- Real-time face detection using OpenCV.
- Face mask classification using a trained deep learning model.
- MobileNetV2 transfer learning architecture.
- Live webcam integration.
- Bounding boxes around detected faces.
- Classification labels and confidence scores.
- Detection statistics dashboard.
- Flask backend for image processing.
- Responsive web interface.
- In-memory webcam frame processing without intentionally saving captured images.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning and model inference |
| MobileNetV2 | Pretrained convolutional neural network |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations and image arrays |
| Flask | Backend and API |
| HTML5 | Web interface structure |
| CSS3 | Styling and responsive design |
| JavaScript | Webcam integration and frontend communication |

## Machine Learning Model

The classification model is based on **MobileNetV2**, a convolutional neural network pretrained on ImageNet.

Transfer learning was used by freezing the pretrained base model and adding custom classification layers for binary classification.

### Model Configuration

- Architecture: MobileNetV2
- Input dimensions: 224 × 224 pixels
- Input format: RGB
- Learning approach: Transfer learning
- Classification: Binary
- Optimizer: Adam
- Loss function: Binary Cross-Entropy
- Training callbacks: Early Stopping and Model Checkpoint

The model includes an image rescaling layer to ensure consistent preprocessing during training and inference.

## Dataset

The project uses the Face Mask Detection dataset from Prajna Bhandary.

Source: [Prajna Bhandary - Face Mask Detection](https://github.com/prajnasb/observations)

The dataset is already organized in the project directory:

```text
dataset/
├── with_mask/
└── without_mask/
```

### Dataset Distribution

| Category | Images |
|---|---:|
| With Mask | 690 |
| Without Mask | 686 |
| **Total** | **1,376** |

The images were validated before training to identify invalid or unreadable files.

### Training and Validation

The dataset was divided into training and validation subsets.

| Subset | Images |
|---|---:|
| Training | 1,101 |
| Validation | 275 |
| **Total** | **1,376** |

Data augmentation was used during training, along with Early Stopping to help reduce overfitting.

### Training Results

The best validation results recorded during training were:

| Metric | Result |
|---|---:|
| Validation Accuracy | 99.27% |
| Validation Loss | 0.02385 |
| Best Epoch | 1 |

These metrics represent validation performance and do not guarantee the same accuracy on unseen real-world images.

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
├── test_environment.py
├── test_prediction.py
├── test_camera.py
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/haninatwi0/face-mask-detection.git
cd face-mask-detection
```

### 2. Create a Virtual Environment

For Windows:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

The trained model is included in the `models/` directory, so you do not need to train it again to use the application.

### 1. Validate the Dataset

```bash
python -m src.validate_dataset
```

### 2. Check the Environment

```bash
python test_environment.py
```

### 3. Start the Flask Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

Allow camera access when prompted.

The application will start capturing webcam frames and displaying face detection and classification results.

## Training the Model

To train the model again using the existing dataset:

```bash
python -m src.train
```

The trained model is saved to:

```text
models/face_mask_detector.keras
```

## Testing

The project includes three test scripts:

**Environment test**

Checks the Python environment and required dependencies.

```bash
python test_environment.py
```

**Prediction test**

Tests the trained model using sample images.

```bash
python test_prediction.py
```

**Camera test**

Checks camera functionality.

```bash
python test_camera.py
```

## Privacy

Webcam frames are sent to the local Flask backend for processing. The application processes these frames in memory and does not intentionally save webcam images or video recordings.

The trained model and dataset are stored separately from webcam processing.

## Limitations

- Detection performance can be affected by lighting and camera quality.
- Faces that are partially obstructed or too small may be difficult to classify.
- The training dataset contains a limited number of images.
- Validation results may differ from real-world performance.
- This project is intended for educational and demonstration purposes.

## Future Improvements

- Expand the dataset with more diverse images.
- Evaluate the model using a separate test dataset.
- Add precision, recall, F1-score, and confusion matrix evaluation.
- Improve detection under different lighting conditions.
- Explore alternative face detection architectures.
- Optimize inference speed for real-time applications.

## Author

**Hanin Atwi**

Computer Science Student | Software Development

- GitHub: [haninatwi0](https://github.com/haninatwi0)

---

Developed as a practical project in computer vision, deep learning, and web application development.