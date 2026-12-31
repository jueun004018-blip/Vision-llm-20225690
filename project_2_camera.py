from ultralytics import YOLO
import cv2
import time
from tts2 import speak

model = YOLO("src/models/YOLO/yolo11n_int8.engine")

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

last_speak_time = 0
SPEAK_COOLDOWN = 5.0

displayed_fps = 0.0
t0 = None
while True:
    start_time = time.perf_counter()

    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    results = model.predict(
        source=frame,   # source image
        conf=0.7,      # Confidence Threshold
        iou=0.5,        # IoU Threshold
        verbose=False,  # no output prints
        classes=[0],   # selected class
    )

    output_frame = results[0].plot()

    if len(results[0].boxes) > 0:
        if t0 is None:
            t0 = time.time()
        elif time.time() - t0 >= 2.5:
            speak("환자분이 입장하셨습니다")
            pose_mode = True
    else:
        t0 = None
        
    cv2.imshow("YOLO Object Detection", output_frame)

cap.release()
cv2.destroyAllWindows()