import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load trained model
model = joblib.load("activity_model.pkl")

# Authorized activities (SAFE)
SAFE_ACTIVITIES = ["walking", "jogging", "sitting", "yoga_meditation"]

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# 🔴 CHANGE THIS PATH TO YOUR TEST VIDEO
video_path = "test_video1.mp4"

cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    label_text = "No Person Detected"
    color = (0, 0, 255)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

        row = []
        for landmark in results.pose_landmarks.landmark:
            row.extend([landmark.x, landmark.y, landmark.z])

        row = np.array(row).reshape(1, -1)
        prediction = model.predict(row)[0]

        if prediction in SAFE_ACTIVITIES:
            label_text = f"SAFE ACTIVITY ({prediction})"
            color = (0, 255, 0)
        else:
            label_text = f"UNSAFE ACTIVITY ({prediction})"
            color = (0, 0, 255)

    cv2.putText(
        frame,
        label_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
    )

    cv2.imshow("Park Surveillance - Test Video", frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()