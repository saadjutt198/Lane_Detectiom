import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

# Import your existing pipeline
from lane_detection import run_pipeline

# ═══════════════════════════════════════════
#  Create FastAPI app
# ═══════════════════════════════════════════
app = FastAPI(title="Lane Detection API")


# ═══════════════════════════════════════════
#  ROUTE 1 — Browser viewer
#  http://localhost:8000/
# ═══════════════════════════════════════════
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Lane Detection Live</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                background: #0a0a0a;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                min-height: 100vh;
                font-family: Arial, sans-serif;
                color: white;
            }
            h1 {
                color: #00ff00;
                margin-bottom: 10px;
                font-size: 28px;
                letter-spacing: 2px;
            }
            .subtitle {
                color: #555;
                margin-bottom: 25px;
                font-size: 14px;
            }
            img {
                border: 2px solid #00ff00;
                border-radius: 10px;
                width: 960px;
                max-width: 95vw;
            }
            .footer {
                margin-top: 20px;
                color: #444;
                font-size: 12px;
            }
        </style>
    </head>
    <body>
        <h1>🚗 Lane Detection System</h1>
        <p class="subtitle">Real-time detection using OpenCV + Hough Transform</p>

        <!-- Pulls live frames continuously from /video -->
        <img src="/video" alt="Live Feed" />

        <p class="footer">Python • OpenCV • FastAPI • NumPy</p>
    </body>
    </html>
    """


# ═══════════════════════════════════════════
#  ROUTE 2 — Live video stream
#  http://localhost:8000/video
# ═══════════════════════════════════════════
def generate_frames():
    """
    Captures webcam frames one by one,
    runs lane detection pipeline on each,
    sends them to browser as a video stream.
    """
    cap = cv2.VideoCapture(0)  # 0 = default webcam

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Error: Cannot access webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run your full lane detection pipeline
        result = run_pipeline(frame)

        # Add live label
        cv2.putText(
            result, "LIVE",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2, (0, 0, 255), 2
        )

        # Convert frame → JPEG bytes
        success, buffer = cv2.imencode('.jpg', result)
        if not success:
            continue

        # Stream format browsers understand
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + buffer.tobytes()
            + b'\r\n'
        )

    cap.release()


@app.get("/video")
def video_stream():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ═══════════════════════════════════════════
#  ROUTE 3 — API status check
#  http://localhost:8000/status
# ═══════════════════════════════════════════
@app.get("/status")
def status():
    return {
        "status":  "running",
        "system":  "Lane Detection API",
        "routes": {
            "/":       "Live browser viewer",
            "/video":  "Raw MJPEG stream",
            "/status": "API health check",
            "/docs":   "API documentation"
        }
    }


# ═══════════════════════════════════════════
#  Start server
# ═══════════════════════════════════════════
if __name__ == "__main__":
    print("Starting Lane Detection API...")
    print("Open browser at: http://localhost:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)