import cv2
import os
import mediapipe as mp
import pandas as pd

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

frames_path = "frames"
data = []
pose_count = 0

for activity in os.listdir(frames_path):
    activity_path = os.path.join(frames_path, activity)

    for image_file in os.listdir(activity_path):
        image_path = os.path.join(activity_path, image_file)

        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = pose.process(image_rgb)

        if results.pose_landmarks:
            pose_count += 1
            row = []

            for landmark in results.pose_landmarks.landmark:
                row.append(landmark.x)
                row.append(landmark.y)
                row.append(landmark.z)

            row.append(activity)
            data.append(row)

print("Total poses detected:", pose_count)

if pose_count == 0:
    print("No poses detected! Check frames.")
else:
    columns = []
    for i in range(33):
        columns += [f"x{i}", f"y{i}", f"z{i}"]

    columns.append("label")

    df = pd.DataFrame(data, columns=columns)
    df.to_csv("pose_data.csv", index=False)

    print("Pose CSV created successfully!")