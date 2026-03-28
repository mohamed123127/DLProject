import cv2
import easyocr
from ultralytics import YOLO

# Load YOLO model (global)
model = YOLO('best.pt')


def startObjectTrackerProcess(frame):
    results = model.track(frame, persist=True, verbose=False)[0]

    tracks = []

    if results.boxes.id is None:
        return tracks

    for box, track_id, conf, cls in zip(
        results.boxes.xyxy,
        results.boxes.id,
        results.boxes.conf,
        results.boxes.cls
    ):
        x1, y1, x2, y2 = map(int, box)
        track_id = int(track_id)
        class_id = int(cls)
        class_name = model.names[class_id]

        tracks.append((x1, y1, x2, y2, class_name, conf, track_id))

    return tracks


def detect_and_read_text(camera_index=1):
    reader = easyocr.Reader(['en'])

    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]

        for box in results.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)

            cropped = frame[y1:y2, x1:x2]

            ocr_results = reader.readtext(cropped)
            text = " ".join([res[1] for res in ocr_results])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if text:
                cv2.putText(frame, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Detection + OCR", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()