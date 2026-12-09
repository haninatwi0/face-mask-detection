/* =========================================
   MASKVISION
   Camera and real-time detection controller
   ========================================= */

document.addEventListener("DOMContentLoaded", () => {
    // Camera elements
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const cameraPlaceholder = document.getElementById("cameraPlaceholder");

    // Buttons
    const startButton = document.getElementById("startButton");
    const stopButton = document.getElementById("stopButton");

    // Status elements
    const systemStatus = document.getElementById("systemStatus");
    const statusText = document.getElementById("statusText");
    const cameraIndicator = document.getElementById("cameraIndicator");
    const liveTag = document.getElementById("liveTag");
    const resolutionTag = document.getElementById("resolutionTag");
    const frameStatus = document.getElementById("frameStatus");
    const sessionStatus = document.getElementById("sessionStatus");

    // Statistics
    const totalFacesElement = document.getElementById("totalFaces");
    const maskedCountElement = document.getElementById("maskedCount");
    const unmaskedCountElement = document.getElementById("unmaskedCount");

    // Distribution
    const maskedBar = document.getElementById("maskedBar");
    const unmaskedBar = document.getElementById("unmaskedBar");
    const distributionLabel = document.getElementById("distributionLabel");

    const context = overlay.getContext("2d");

    // Internal state
    let cameraStream = null;
    let detectionActive = false;
    let requestInProgress = false;
    let animationTimer = null;
    let sessionStarted = false;

    const CAPTURE_INTERVAL = 250;
    const API_ENDPOINT = "/predict";

    // Hidden canvas used to capture webcam frames.
    const captureCanvas = document.createElement("canvas");
    const captureContext = captureCanvas.getContext("2d");

    // -----------------------------------------
    // Status management
    // -----------------------------------------

    function updateStatus(status, message) {
        systemStatus.classList.remove(
            "is-running",
            "is-error"
        );

        if (status === "running") {
            systemStatus.classList.add("is-running");
        }

        if (status === "error") {
            systemStatus.classList.add("is-error");
        }

        statusText.textContent = message;
    }

    function updateCameraIndicator(isActive) {
        cameraIndicator.classList.toggle(
            "is-running",
            isActive
        );

        cameraIndicator.innerHTML = isActive
            ? '<span class="status-dot"></span> Online'
            : '<span class="status-dot"></span> Offline';

        liveTag.classList.toggle("active", isActive);
    }

    // -----------------------------------------
    // Statistics
    // -----------------------------------------

    function updateStatistics(data) {
        const total = Number(data.total_faces) || 0;
        const masked = Number(data.masked) || 0;
        const unmasked = Number(data.unmasked) || 0;

        totalFacesElement.textContent = total;
        maskedCountElement.textContent = masked;
        unmaskedCountElement.textContent = unmasked;

        if (total > 0) {
            const maskedPercentage = (masked / total) * 100;
            const unmaskedPercentage = (unmasked / total) * 100;

            maskedBar.style.width = `${maskedPercentage}%`;
            unmaskedBar.style.width = `${unmaskedPercentage}%`;

            distributionLabel.textContent = `${total} face${total === 1 ? "" : "s"}`;
        } else {
            maskedBar.style.width = "0%";
            unmaskedBar.style.width = "0%";

            distributionLabel.textContent = "No faces detected";
        }
    }

    function resetStatistics() {
        totalFacesElement.textContent = "0";
        maskedCountElement.textContent = "0";
        unmaskedCountElement.textContent = "0";

        maskedBar.style.width = "0%";
        unmaskedBar.style.width = "0%";

        distributionLabel.textContent = "No data";
    }

    // -----------------------------------------
    // Camera initialization
    // -----------------------------------------

    async function startCamera() {
        if (!navigator.mediaDevices?.getUserMedia) {
            throw new Error(
                "Camera access is unavailable. Use localhost or HTTPS in a supported browser."
            );
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user",
                width: {
                    ideal: 640
                },
                height: {
                    ideal: 480
                }
            },
            audio: false
        });

        video.srcObject = cameraStream;

        await new Promise((resolve, reject) => {
            video.onloadedmetadata = resolve;
            video.onerror = () => reject(
                new Error("Unable to load the camera stream.")
            );
        });

        await video.play();

        captureCanvas.width = video.videoWidth;
        captureCanvas.height = video.videoHeight;

        overlay.width = video.videoWidth;
        overlay.height = video.videoHeight;

        resolutionTag.textContent =
            `${video.videoWidth} × ${video.videoHeight}`;

        video.style.display = "block";
        overlay.style.display = "block";
        cameraPlaceholder.style.display = "none";

        updateCameraIndicator(true);
    }

    // -----------------------------------------
    // Face detection drawing
    // -----------------------------------------

    function drawDetections(faces, frameWidth, frameHeight) {
        context.clearRect(
            0,
            0,
            overlay.width,
            overlay.height
        );

        if (!Array.isArray(faces)) {
            return;
        }

        const scaleX = overlay.width / (frameWidth || overlay.width);
        const scaleY = overlay.height / (frameHeight || overlay.height);

        faces.forEach((face) => {
            const x = Number(face.x) * scaleX;
            const y = Number(face.y) * scaleY;
            const width = Number(face.width) * scaleX;
            const height = Number(face.height) * scaleY;

            if (
                !Number.isFinite(x) ||
                !Number.isFinite(y) ||
                !Number.isFinite(width) ||
                !Number.isFinite(height) ||
                width <= 0 ||
                height <= 0
            ) {
                return;
            }

            const hasMask = face.label === "With Mask";

            const color = hasMask
                ? "#8cb8a8"
                : "#e0b97f";

            const label = hasMask
                ? "WITH MASK"
                : "WITHOUT MASK";

            const confidence = Number(face.confidence) || 0;

            const displayLabel =
                `${label}  ${confidence.toFixed(1)}%`;

            // Bounding box
            context.strokeStyle = color;
            context.lineWidth = 3;
            context.strokeRect(x, y, width, height);

            // Corner details
            const cornerLength = Math.min(
                13,
                width / 4,
                height / 4
            );

            context.lineWidth = 4;

            context.beginPath();

            // Top-left
            context.moveTo(x, y + cornerLength);
            context.lineTo(x, y);
            context.lineTo(x + cornerLength, y);

            // Top-right
            context.moveTo(x + width - cornerLength, y);
            context.lineTo(x + width, y);
            context.lineTo(x + width, y + cornerLength);

            // Bottom-left
            context.moveTo(x, y + height - cornerLength);
            context.lineTo(x, y + height);
            context.lineTo(x + cornerLength, y + height);

            // Bottom-right
            context.moveTo(
                x + width - cornerLength,
                y + height
            );

            context.lineTo(x + width, y + height);
            context.lineTo(x + width, y + height - cornerLength);

            context.stroke();

            // Detection label
            context.save();

            // Keep text readable despite the mirrored canvas.
            context.translate(overlay.width, 0);
            context.scale(-1, 1);

            context.font = "bold 11px Arial";

            const textWidth = context.measureText(
                displayLabel
            ).width;

            const labelWidth = textWidth + 16;
            const labelHeight = 25;

            const labelY = Math.max(
                0,
                y - labelHeight - 5
            );

            context.fillStyle = color;

            context.fillRect(
                overlay.width - x - labelWidth,
                labelY,
                labelWidth,
                labelHeight
            );

            context.fillStyle = "#203c32";

            context.fillText(
                displayLabel,
                overlay.width - x - labelWidth + 8,
                labelY + 17
            );

            context.restore();
        });
    }

    // -----------------------------------------
    // Capture and send frames
    // -----------------------------------------

    async function processFrame() {
        if (
            !detectionActive ||
            requestInProgress ||
            video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
        ) {
            return;
        }

        requestInProgress = true;

        try {
            captureContext.drawImage(
                video,
                0,
                0,
                captureCanvas.width,
                captureCanvas.height
            );

            const imageData = captureCanvas.toDataURL(
                "image/jpeg",
                0.75
            );

            const response = await fetch(API_ENDPOINT, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    image: imageData
                })
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));

                throw new Error(
                    errorData.error || `Server error: ${response.status}`
                );
            }

            const data = await response.json();

            if (!detectionActive) {
                return;
            }

            drawDetections(
                data.faces,
                data.frame_width,
                data.frame_height
            );

            updateStatistics(data);

            frameStatus.textContent = "PROCESSING";
        } catch (error) {
            console.error("Detection error:", error);

            if (detectionActive) {
                updateStatus("error", "Detection interrupted");
                frameStatus.textContent = "ERROR";
                sessionStatus.textContent = "Connection error";
            }
        } finally {
            requestInProgress = false;
        }
    }

    // -----------------------------------------
    // Detection loop
    // -----------------------------------------

    function detectionLoop() {
        if (!detectionActive) {
            return;
        }

        processFrame().finally(() => {
            if (detectionActive) {
                animationTimer = setTimeout(
                    detectionLoop,
                    CAPTURE_INTERVAL
                );
            }
        });
    }

    // -----------------------------------------
    // Start detection
    // -----------------------------------------

    async function startDetection() {
        if (detectionActive) {
            return;
        }

        startButton.disabled = true;
        startButton.textContent = "Starting camera...";

        try {
            await startCamera();

            detectionActive = true;

            updateStatus("running", "Detection active");

            sessionStatus.textContent = "Active";
            frameStatus.textContent = "PROCESSING";

            stopButton.disabled = false;
            startButton.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none">
                    <path
                        d="M9 6.5V17.5L18 12L9 6.5Z"
                        fill="currentColor"
                    />
                </svg>
                Detection running
            `;

            if (!sessionStarted) {
                sessionStarted = true;
            }

            resetStatistics();
            context.clearRect(0, 0, overlay.width, overlay.height);

            detectionLoop();

        } catch (error) {
            console.error("Camera initialization failed:", error);

            updateStatus("error", "Camera unavailable");

            sessionStatus.textContent = "Not started";
            frameStatus.textContent = "ERROR";

            alert(
                `Unable to start the camera.\n\n${error.message}`
            );

            stopCamera();
        } finally {
            startButton.disabled = false;

            if (!detectionActive) {
                startButton.innerHTML = `
                    <svg viewBox="0 0 24 24" fill="none">
                        <path
                            d="M9 6.5V17.5L18 12L9 6.5Z"
                            fill="currentColor"
                        />
                    </svg>
                    Start detection
                `;
            }
        }
    }

    // -----------------------------------------
    // Stop detection
    // -----------------------------------------

    function stopCamera() {
        detectionActive = false;

        if (animationTimer !== null) {
            clearTimeout(animationTimer);
            animationTimer = null;
        }

        if (cameraStream) {
            cameraStream.getTracks().forEach((track) => {
                track.stop();
            });

            cameraStream = null;
        }

        video.pause();
        video.srcObject = null;

        video.style.display = "none";
        overlay.style.display = "none";
        cameraPlaceholder.style.display = "flex";

        context.clearRect(
            0,
            0,
            overlay.width,
            overlay.height
        );

        updateCameraIndicator(false);
        updateStatus("ready", "System ready");

        resolutionTag.textContent = "Waiting for camera";
        frameStatus.textContent = "STANDBY";
        sessionStatus.textContent = "Stopped";

        startButton.disabled = false;
        startButton.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none">
                <path
                    d="M9 6.5V17.5L18 12L9 6.5Z"
                    fill="currentColor"
                />
            </svg>
            Start detection
        `;

        stopButton.disabled = true;
    }

    // -----------------------------------------
    // Event listeners
    // -----------------------------------------

    startButton.addEventListener(
        "click",
        startDetection
    );

    stopButton.addEventListener(
        "click",
        stopCamera
    );

    window.addEventListener("beforeunload", () => {
        detectionActive = false;

        if (cameraStream) {
            cameraStream.getTracks().forEach((track) => {
                track.stop();
            });
        }
    });

    // Initial interface state
    updateStatus("ready", "System ready");
    updateCameraIndicator(false);
    resetStatistics();
});