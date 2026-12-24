import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])

    magnitude1 = np.linalg.norm(vector1)
    magnitude2 = np.linalg.norm(vector2)

    if magnitude1 == 0 or magnitude2 == 0:
        return 0.0

    cosine = np.dot(vector1, vector2) / (magnitude1 * magnitude2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task")  # 모델 경로 지정하는 옵션
options = vision.PoseLandmarkerOptions(base_options=base_option, num_poses=1)                        # 모델 경로와 최대 인원 수 지정
pose_detector = vision.PoseLandmarker.create_from_options(options)                                   # 해당 옵션으로 신체 검출하는 객체 생성
connections = vision.PoseLandmarksConnections.POSE_LANDMARKS                                         # 각 landmark를 잇는 연결선 정보

mouth_shoulder_ear = (9, 11, 7)
angle_threshold = 30    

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

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    angle = 0     
    status = "No detected"
    
    status = "Warning" if angle > angle_threshold else "OK"
    
    if result.pose_landmarks:
        h, w = frame.shape[:2]

        for pose in result.pose_landmarks:
            points = [(int(p.x * w), int(p.y * h)) for p in pose]
            mouth = points[9]  # (_, _)
            shoulder = points[11]
            ear = points[7]
            angle = calculate_angle(pose[9], pose[11], pose[7])

            for c in connections:
                cv2.line(frame, points[c.start], points[c.end], (0, 255, 0), 2)

            for point in points:
                cv2.circle(frame, point, 5, (255, 0, 0), -1)

    
    cv2.putText(frame, f"Angle: {angle:.1f}", (20,35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(frame, status, (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    
    cv2.imshow("MediaPipe Pose Detection", frame)

pose_detector.close()
cap.release()
cv2.destroyAllWindows()