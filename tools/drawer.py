import cv2
import winsound
import time
import threading
import os

def alarm():
    print(os.path.abspath("../resources/123.wav"))
    winsound.PlaySound("C:/Users/Louahchi Mohamed/Desktop/tous/Learning/Univ/DL/Project/resources/123.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)

def trigger_alarm():
    thread = threading.Thread(target=alarm, daemon=True)
    thread.start()

def drawDetectedObject(tracks, frame, object_zones):
    h, w, _ = frame.shape
    mid_x = w // 2

    cv2.line(frame, (mid_x, 0), (mid_x, h), (255, 0, 0), 2)

    cv2.putText(frame, "store", (mid_x // 4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, "outside", (mid_x + mid_x // 4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    for x1, y1, x2, y2, class_name, conf, track_id in tracks:

        cx = (x1 + x2) // 2
        current_zone = "Store" if cx < mid_x else "Outside"

        # 🧠 USE CLASS NAME ONLY
        if class_name in object_zones:
            prev_zone = object_zones[class_name]

            if prev_zone == "Store" and current_zone == "Outside":
                trigger_alarm()
                print(f"🚨 {class_name} wad Stolen")
            elif prev_zone == "Outside" and current_zone == "Store":
                    winsound.PlaySound(None, winsound.SND_PURGE)

        # update memory by CLASS ONLY
        object_zones[class_name] = current_zone

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"{class_name} {conf:.2f} Zone:{current_zone}"
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame