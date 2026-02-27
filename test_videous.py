import cv2
import mediapipe as mp
import numpy as np
import joblib

model = joblib.load("activity_model.pkl")

SAFE_ACTIVITIES = ["walking", "jogging", "sitting", "yoga_meditation"]

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

video_path = "test_videous.mp4"
cap = cv2.VideoCapture(video_path)

prev_center = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    label_text = "UNSAFE ACTIVITY"
    color = (0, 0, 255)

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        landmarks = results.pose_landmarks.landmark
        center_x = landmarks[0].x
        center_y = landmarks[0].y

        if prev_center:
            speed = abs(center_x - prev_center[0]) + abs(center_y - prev_center[1])

            if speed > 0.04:   # abnormal fast movement
                label_text = "UNSAFE ACTIVITY (Abnormal Movement)"
                color = (0, 0, 255)
            else:
                row = []
                for lm in landmarks:
                    row.extend([lm.x, lm.y, lm.z])

                row = np.array(row).reshape(1, -1)
                prediction = model.predict(row)[0]

                if prediction in SAFE_ACTIVITIES:
                    label_text = f"SAFE ACTIVITY ({prediction})"
                    color = (0, 255, 0)

        prev_center = (center_x, center_y)

    cv2.putText(
        frame,
        label_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
    )

    cv2.imshow("Park Surveillance - Safety Check", frame)

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()