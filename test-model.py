# Install required packages (only first time)
# Import libraries
from ultralytics import YOLO
import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
import os
import time

# ------------------------------
# Load YOLOv8 model
# ------------------------------
model = YOLO('yolov8n.pt')  # small YOLOv8 model (fast)

# ------------------------------
# Initialize DeepSORT tracker
# ------------------------------
tracker = DeepSort(max_age=30)

# ------------------------------
# Open live camera
# ------------------------------
cap = cv2.VideoCapture(0)  # 0 = default webcam

# Folder to save output images
output_folder = "output_frames"
os.makedirs(output_folder, exist_ok=True)

# Detection interval (seconds)
interval = 1
last_detection_time = 0
frame_count = 0

# ------------------------------
# Process live camera frames
# ------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    if current_time - last_detection_time >= interval:
        # Run YOLO detection
        results = model(frame)[0]
        detections = []
        for box, conf, cls in zip(results.boxes.xyxy, results.boxes.conf, results.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            detections.append(([x1, y1, x2, y2], conf, int(cls)))

        # Update tracker
        tracks = tracker.update_tracks(detections, frame=frame)

        # Draw bounding boxes and IDs
        if 'tracks' in locals():
            for track in tracks:
                x1, y1, x2, y2 = map(int, track.to_ltrb())
                track_id = track.track_id
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Save the frame
        output_path = os.path.join(output_folder, f"frame_{frame_count}.jpg")
        cv2.imwrite(output_path, frame)
        print(f"Saved: {output_path}")
        last_detection_time = current_time
        frame_count += 1

    # Display frame in Colab
    # Use cv2_imshow in Colab
    from google.colab.patches import cv2_imshow
    cv2_imshow(frame)

    # Press 'q' to exit (not always practical in Colab)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Done! Frames saved every 1 second in 'output_frames' folder.")
