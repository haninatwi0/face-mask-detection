import threading
import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.predict import MaskPredictor
from src.face_detector import FaceDetector


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="MaskVision | AI Face Mask Detection",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# MaskVision styling
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #5b8e7d;
    --secondary: #8cb8a8;
    --light-green: #e9f5ee;
    --cream: #f7f3e9;
    --dark: #263d35;
    --text: #344d43;
    --muted: #82928a;
    --border: #e2e9e2;
}

.stApp {
    background: #f7f3e9;
    color: #263d35;
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1440px;
    padding: 1.5rem 6.5% 2rem;
}

h1, h2, h3, p {
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}

.topbar {
    min-height: 75px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid rgba(91,142,125,.16);
    margin-bottom: 25px;
}

.brand {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -.8px;
    color: #263d35;
}

.brand span {
    color: #5b8e7d;
}

.brand-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 38px;
    height: 38px;
    margin-right: 9px;
    border-radius: 12px;
    background: #5b8e7d;
    color: white;
    font-size: 19px;
}

.nav-links {
    display: flex;
    gap: 28px;
    color: #77867e;
    font-size: 12px;
    font-weight: 650;
}

.nav-links a {
    color: #77867e;
    text-decoration: none;
}

.nav-links a:hover {
    color: #5b8e7d;
}

.system-pill {
    padding: 9px 13px;
    border: 1px solid #dce9df;
    border-radius: 30px;
    background: rgba(233,245,238,.7);
    color: #5b8e7d;
    font-size: 11px;
    font-weight: 700;
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    margin-right: 7px;
    border-radius: 50%;
    background: #8cb8a8;
}

.hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 310px;
    padding: 45px 0 55px;
}

.eyebrow {
    color: #5b8e7d;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    margin: 19px 0 15px;
    color: #263d35;
    font-size: clamp(38px, 5vw, 59px);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -2.5px;
}

.hero h1 span {
    color: #5b8e7d;
}

.hero p {
    max-width: 490px;
    color: #78877f;
    font-size: 14px;
    line-height: 1.8;
}

.hero-decoration {
    width: 190px;
    height: 190px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-right: 7%;
    border: 1px dashed #bcd8c1;
    border-radius: 50%;
    background: rgba(233,245,238,.4);
}

.hero-decoration-inner {
    width: 112px;
    height: 112px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid #bcd8c1;
    border-radius: 28px;
    background: #e9f5ee;
    box-shadow: 0 15px 35px rgba(91,142,125,.12);
    font-size: 53px;
    transform: rotate(-5deg);
}

.section-divider {
    height: 1px;
    background: rgba(91,142,125,.17);
    margin: 5px 0 35px;
}

.section-overline {
    color: #5b8e7d;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
}

.section-title {
    margin: 8px 0 5px;
    color: #263d35;
    font-size: 29px;
    font-weight: 750;
    letter-spacing: -1px;
}

.section-description {
    color: #829087;
    font-size: 12px;
    line-height: 1.7;
}

.panel {
    padding: 21px;
    border: 1px solid rgba(91,142,125,.13);
    border-radius: 19px;
    background: white;
    box-shadow: 0 12px 36px rgba(49,77,64,.07);
}

.panel-title {
    color: #263d35;
    font-size: 15px;
    font-weight: 750;
}

.panel-subtitle {
    margin-top: 4px;
    color: #94a098;
    font-size: 10px;
}

.camera-stage {
    padding: 12px;
    border-radius: 13px;
    background: radial-gradient(circle at 50% 40%,#345548 0%,#203c32 65%,#172b24 100%);
    color: #f7f3e9;
}

.camera-stage p {
    margin: 5px 0;
    color: #d5e3da;
    font-size: 10px;
}

.camera-label {
    color: #bcd8c1;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.3px;
}

.metric-main {
    padding: 19px;
    border-radius: 13px;
    background: #5b8e7d;
    color: white;
}

.metric-main .label {
    color: #e2eee6;
    font-size: 9px;
    font-weight: 750;
    letter-spacing: 1.2px;
}

.metric-main .value {
    margin-top: 8px;
    font-size: 42px;
    font-weight: 800;
    line-height: 1;
}

.metric-main .description {
    margin-top: 8px;
    color: #e1eee5;
    font-size: 10px;
}

.metric-card {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 10px;
    padding: 13px;
    border: 1px solid #edf0ec;
    border-radius: 11px;
    background: white;
}

.metric-card span {
    color: #344d43;
    font-size: 11px;
    font-weight: 700;
}

.metric-card strong {
    color: #263d35;
    font-size: 21px;
}

.metric-card small {
    display: block;
    margin-top: 3px;
    color: #98a29b;
    font-size: 9px;
}

.about-card {
    min-height: 160px;
    padding: 21px;
    border: 1px solid rgba(91,142,125,.15);
    border-radius: 15px;
    background: rgba(255,255,255,.7);
}

.about-icon {
    font-size: 23px;
}

.about-card h3 {
    margin: 13px 0 7px;
    color: #263d35;
    font-size: 14px;
    font-weight: 750;
}

.about-card p {
    color: #87948c;
    font-size: 11px;
    line-height: 1.7;
}

.footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-top: 35px;
    padding: 24px 0 5px;
    border-top: 1px solid rgba(91,142,125,.17);
    color: #929d95;
    font-size: 10px;
}

.footer strong {
    color: #5b8e7d;
    font-size: 14px;
}

div[data-testid="stMetric"] {
    padding: 12px;
    border: 1px solid #edf0ec;
    border-radius: 11px;
    background: white;
}

div[data-testid="stMetricLabel"] {
    color: #829087;
}

div[data-testid="stMetricValue"] {
    color: #263d35;
}

.stAlert {
    border-radius: 10px;
}

div[data-testid="stVideo"] {
    border-radius: 12px;
    overflow: hidden;
}

@media(max-width: 780px) {
    .block-container {
        padding-left: 4%;
        padding-right: 4%;
    }
    .hero-decoration {
        display: none;
    }
    .nav-links {
        gap: 12px;
    }
}

@media(max-width: 560px) {
    .block-container {
        padding-left: 18px;
        padding-right: 18px;
    }
    .hero h1 {
        font-size: 39px;
    }
    .nav-links {
        display: none;
    }
    .footer {
        flex-wrap: wrap;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Detection system
# --------------------------------------------------

@st.cache_resource
def load_detection_system():
    return MaskPredictor(), FaceDetector()


class DetectionStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.total = 0
        self.masked = 0
        self.unmasked = 0
        self.error = None

    def update(self, total, masked, unmasked, error=None):
        with self.lock:
            self.total = total
            self.masked = masked
            self.unmasked = unmasked
            self.error = error

    def snapshot(self):
        with self.lock:
            return {
                "total": self.total,
                "masked": self.masked,
                "unmasked": self.unmasked,
                "error": self.error
            }


class MaskVideoProcessor(VideoProcessorBase):
    def __init__(self, predictor, detector, stats):
        self.predictor = predictor
        self.detector = detector
        self.stats = stats

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        # Mirror the camera view, matching the original MaskVision UI.
        image = cv2.flip(image, 1)
        result_frame = image.copy()

        masked_count = 0
        unmasked_count = 0

        try:
            faces = self.detector.detect_faces(image)

            for (x, y, w, h) in faces:
                face = image[y:y + h, x:x + w]

                if face.size == 0:
                    continue

                result = self.predictor.predict(face)
                label = result["label"]
                confidence = result["confidence"]

                if label == "With Mask":
                    masked_count += 1
                    color = (142, 184, 140)
                else:
                    unmasked_count += 1
                    color = (137, 185, 224)

                cv2.rectangle(
                    result_frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                text = f"{label}: {confidence:.1f}%"

                text_y = max(y - 12, 25)

                cv2.putText(
                    result_frame,
                    text,
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    cv2.LINE_AA
                )

            self.stats.update(
                len(faces),
                masked_count,
                unmasked_count
            )

        except Exception as error:
            self.stats.update(0, 0, 0, str(error))

        return av.VideoFrame.from_ndarray(
            result_frame,
            format="bgr24"
        )


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown("""
<div class="topbar">
    <div class="brand">
        <span class="brand-icon">⌑</span>
        Mask<span>Vision</span>
    </div>
    <div class="nav-links">
        <a href="#overview">Overview</a>
        <a href="#detection">Detection</a>
        <a href="#about">About</a>
    </div>
    <div class="system-pill">
        <span class="status-dot"></span>
        AI SYSTEM
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Hero
# --------------------------------------------------

st.markdown("""
<div id="overview" class="hero">
    <div>
        <div class="eyebrow">COMPUTER VISION &amp; DEEP LEARNING</div>
        <h1>Intelligent detection.<br>
        <span>Real-time insights.</span></h1>
        <p>
            An AI-powered face mask detection system combining
            computer vision and deep learning to identify faces
            and classify mask usage through a live camera feed.
        </p>
    </div>
    <div class="hero-decoration">
        <div class="hero-decoration-inner">😷</div>
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Load model
# --------------------------------------------------

try:
    predictor, detector = load_detection_system()
    model_ready = True
except Exception as error:
    model_ready = False
    st.error(f"Could not load the detection system: {error}")
    st.stop()


# --------------------------------------------------
# Initialize session statistics
# --------------------------------------------------

if "maskvision_stats" not in st.session_state:
    st.session_state.maskvision_stats = DetectionStats()

stats = st.session_state.maskvision_stats


# --------------------------------------------------
# Detection dashboard
# --------------------------------------------------

st.markdown('<div id="detection"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

heading_col, status_col = st.columns([3, 1])

with heading_col:
    st.markdown("""
    <div class="section-overline">LIVE ANALYSIS</div>
    <div class="section-title">Detection workspace</div>
    <div class="section-description">
        Start your camera to detect faces and classify mask usage.
    </div>
    """, unsafe_allow_html=True)

with status_col:
    st.markdown("""
    <div style="text-align:right; padding-top:15px;">
        <span class="system-pill">
            <span class="status-dot"></span>
            MODEL READY
        </span>
    </div>
    """, unsafe_allow_html=True)

camera_col, analytics_col = st.columns([1.7, 0.85], gap="large")


# --------------------------------------------------
# Camera panel
# --------------------------------------------------

with camera_col:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Camera workspace</div>
        <div class="panel-subtitle">
            Live camera feed and face classification
        </div>
        <br>
        <div class="camera-stage">
            <div class="camera-label">MASKVISION / CAMERA 01</div>
            <p>Live video processing with AI face detection</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    webrtc_ctx = webrtc_streamer(
        key="maskvision-camera",
        video_processor_factory=lambda: MaskVideoProcessor(
            predictor,
            detector,
            stats
        ),
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "Allow camera access in your browser when prompted. "
        "Use the controls above to start or stop the camera."
    )


# --------------------------------------------------
# Analytics panel
# --------------------------------------------------

with analytics_col:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">Detection analytics</div>
        <div class="panel-subtitle">
            Live classification statistics
        </div>
    </div>
    """, unsafe_allow_html=True)

    @st.fragment(run_every="1s")
    def render_statistics():
        current = stats.snapshot()

        st.markdown(f"""
        <div class="metric-main">
            <div class="label">TOTAL FACES DETECTED</div>
            <div class="value">{current["total"]}</div>
            <div class="description">
                Faces currently visible in the camera
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div>
                <span>With Mask</span>
                <small>Mask detected</small>
            </div>
            <strong>{current["masked"]}</strong>
        </div>
        <div class="metric-card">
            <div>
                <span>Without Mask</span>
                <small>No mask detected</small>
            </div>
            <strong>{current["unmasked"]}</strong>
        </div>
        """, unsafe_allow_html=True)

        total = current["masked"] + current["unmasked"]

        if total > 0:
            masked_percent = current["masked"] / total * 100
            unmasked_percent = current["unmasked"] / total * 100
        else:
            masked_percent = 0
            unmasked_percent = 0

        st.markdown(f"""
        <br>
        <div style="display:flex;justify-content:space-between;
                    color:#263d35;font-size:10px;font-weight:750;">
            <span>Classification distribution</span>
            <span style="color:#9aa59e;">{total} classified</span>
        </div>
        <div style="height:8px;display:flex;overflow:hidden;
                    margin-top:12px;border-radius:20px;
                    background:#eef1ed;">
            <div style="width:{masked_percent}%;
                        background:#5b8e7d;"></div>
            <div style="width:{unmasked_percent}%;
                        background:#d7b98a;"></div>
        </div>
        <div style="display:flex;gap:15px;margin-top:12px;
                    color:#8a968e;font-size:9px;">
            <span>● With mask</span>
            <span style="color:#b99b70;">● Without mask</span>
        </div>
        """, unsafe_allow_html=True)

        if current["error"]:
            st.error(f"Processing error: {current['error']}")

        if not webrtc_ctx.state.playing:
            st.caption("Session status: Camera inactive")
        else:
            st.caption("Session status: Live detection running")

    render_statistics()


# --------------------------------------------------
# About section
# --------------------------------------------------

st.markdown('<div id="about"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

st.markdown("""
<div class="section-overline">THE TECHNOLOGY</div>
<div class="section-title">Built with computer vision.</div>
<div class="section-description">
    A combination of deep learning and image processing
    technologies powers the MaskVision detection system.
</div>
""", unsafe_allow_html=True)

tech1, tech2, tech3 = st.columns(3, gap="medium")

with tech1:
    st.markdown("""
    <div class="about-card">
        <div class="about-icon">🧠</div>
        <h3>MobileNetV2</h3>
        <p>
            A convolutional neural network architecture used
            to classify detected faces as with mask or without mask.
        </p>
    </div>
    """, unsafe_allow_html=True)

with tech2:
    st.markdown("""
    <div class="about-card">
        <div class="about-icon">👁️</div>
        <h3>OpenCV</h3>
        <p>
            Computer vision tools used for face detection,
            image processing, and drawing prediction results.
        </p>
    </div>
    """, unsafe_allow_html=True)

with tech3:
    st.markdown("""
    <div class="about-card">
        <div class="about-icon">⚙️</div>
        <h3>Streamlit &amp; Python</h3>
        <p>
            The application interface and real-time video
            processing are powered by Python and Streamlit.
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <strong>MaskVision</strong>
    <span>AI-powered face mask detection · Computer Vision Project</span>
    <span>2026</span>
</div>
""", unsafe_allow_html=True)
