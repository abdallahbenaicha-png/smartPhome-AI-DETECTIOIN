!pip install -q ultralytics

import cv2
import numpy as np
import base64
import time

from ultralytics import YOLO
from IPython.display import display, HTML, Javascript
from google.colab.output import eval_js

# =====================================
# 1. LOAD YOLO MODEL
# =====================================

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("YOLO READY!")

# =====================================
# 2. CAMERA INTERFACE
# =====================================

display(HTML("""
<div style="text-align:center">
    <h3>REAL-TIME YOLO OBJECT DETECTION</h3>

    <video id="video" autoplay playsinline muted
        style="width:100%;max-width:640px;border:3px solid green">
    </video>

    <h4 id="status">Starting camera...</h4>

    <img id="output"
        style="width:100%;max-width:640px;border:3px solid blue">

    <br>
    <button id="stopBtn">STOP DETECTION</button>
</div>
"""))

display(Javascript("""
(async () => {
    try {
        const video = document.getElementById("video");

        window.yoloStop = false;

        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "environment",
                width: 640,
                height: 480
            },
            audio: false
        });

        video.srcObject = stream;
        await video.play();

        window.yoloStream = stream;

        document.getElementById("status").innerText =
            "CAMERA CONNECTED - DETECTION ACTIVE";

        document.getElementById("stopBtn").onclick = () => {
            window.yoloStop = true;
            stream.getTracks().forEach(t => t.stop());
            document.getElementById("status").innerText =
                "DETECTION STOPPED";
        };

    } catch(error) {
        document.getElementById("status").innerText =
            "CAMERA ERROR: " + error.message;
    }
})();
"""))

# =====================================
# 3. WAIT FOR CAMERA
# =====================================

print("Waiting for camera...")

while True:
    ready = eval_js("""
        (() => {
            const v = document.getElementById("video");
            return !!(v && v.videoWidth > 0);
        })()
    """)

    if ready:
        break

    time.sleep(0.2)

print("Camera ready! YOLO started.")

# =====================================
# 4. REAL-TIME OBJECT DETECTION
# =====================================

try:
    while True:

        stopped = eval_js("window.yoloStop === true")

        if stopped:
            break

        # Capture current video frame
        data = eval_js("""
            (() => {
                const video = document.getElementById("video");

                if (!video || video.videoWidth === 0)
                    return null;

                const canvas = document.createElement("canvas");

                canvas.width = 640;
                canvas.height = 480;

                const ctx = canvas.getContext("2d");

                ctx.drawImage(video, 0, 0, 640, 480);

                return canvas.toDataURL("image/jpeg", 0.7);
            })()
        """)

        if data is None:
            continue

        # Convert frame to OpenCV
        img_bytes = base64.b64decode(data.split(",")[1])

        frame = cv2.imdecode(
            np.frombuffer(img_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )

        # =================================
        # YOLO OBJECT DETECTION
        # =================================

        results = model.predict(
            source=frame,
            conf=0.25,
            imgsz=416,
            verbose=False
        )

        # Draw bounding boxes and labels
        annotated_frame = results[0].plot()

        # =================================
        # DISPLAY DETECTION VIDEO
        # =================================

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 65]
        )

        if success:

            encoded = base64.b64encode(
                buffer
            ).decode("utf-8")

            eval_js("""
                (data) => {
                    document.getElementById("output").src = data;
                }
            """ if False else
            "true")

            eval_js(
                "document.getElementById('output').src = "
                "'data:image/jpeg;base64," + encoded + "';"
            )

        # Show detected objects in Python output
        detected = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            name = model.names[class_id]
            detected.append(name)

        if detected:
            print("Detected:", ", ".join(set(detected)))

except KeyboardInterrupt:
    print("Detection interrupted.")

finally:
    try:
        eval_js("""
            (() => {
                if (window.yoloStream) {
                    window.yoloStream.getTracks().forEach(
                        t => t.stop()
                    );
                }
                window.yoloStop = true;
            })()
        """)
    except:
        pass

    print("YOLO STOPPED")
