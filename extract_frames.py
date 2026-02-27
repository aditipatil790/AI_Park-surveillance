import cv2
import os

dataset_path = "dataset"
output_path = "frames"

print("Checking dataset folder...")

if not os.path.exists(dataset_path):
    print("Dataset folder not found!")
    exit()

if not os.path.exists(output_path):
    os.makedirs(output_path)

video_count = 0
frame_total = 0

for activity in os.listdir(dataset_path):
    activity_path = os.path.join(dataset_path, activity)

    if not os.path.isdir(activity_path):
        continue

    print(f"\nScanning activity folder: {activity}")

    output_activity_path = os.path.join(output_path, activity)
    os.makedirs(output_activity_path, exist_ok=True)

    # Walk through folder and subfolders
    for root, dirs, files in os.walk(activity_path):
        for file in files:
            if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):

                video_path = os.path.join(root, file)
                print("Processing video:", video_path)

                cap = cv2.VideoCapture(video_path)
                frame_count = 0
                frame_skip = 20   # save 1 frame every 20 frames

                video_count += 1

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    if frame_count % frame_skip == 0:
                        frame_name = f"{activity}_{video_count}_{frame_count}.jpg"
                        frame_path = os.path.join(output_activity_path, frame_name)
                        cv2.imwrite(frame_path, frame)
                        frame_total += 1

                    frame_count += 1

                cap.release()

print("\nVideos processed:", video_count)
print("Total frames saved:", frame_total)
print("Frame extraction completed!")