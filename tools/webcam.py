import cv2
import time
from tools.drawer import drawDetectedObject
from ultralytics import YOLO
from tools.models import startObjectTrackerProcess

object_zones = {}

def open_webcam():
    cap = cv2.VideoCapture(1)  # 0 = default camera

    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to quit the webcam window")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame. Exiting...")
            break

        # Show the frame
        cv2.imshow('Webcam Feed', frame)

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


def start_webcam_detection(camera_index=1):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to quit")

    last_detection_time = 0
    interval = 1
    tracks = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()

        if current_time - last_detection_time >= interval:
            tracks = startObjectTrackerProcess(frame)
            last_detection_time = current_time

        frame = drawDetectedObject(tracks, frame,object_zones)

        cv2.imshow("Webcam Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()