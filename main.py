import cv2
import numpy as np
import tkinter as tk

def starter():
    urls = [
        "http://192.168.100.106:4747/video",
        "http://192.168.100.21:4747/video",
    ]

    caps = [cv2.VideoCapture(url) for url in urls]

    # 📺 get real screen size
    root = tk.Tk()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()

    cv2.namedWindow("CCTV", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("CCTV", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cell_w = screen_w // 2
    cell_h = screen_h // 2

    while True:
        canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        for i in range(4):  # always 4 cells
            row = i // 2
            col = i % 2

            y1 = row * cell_h
            y2 = y1 + cell_h
            x1 = col * cell_w
            x2 = x1 + cell_w

            # 🧱 default empty cell
            cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

            if i < len(caps):
                ret, frame = caps[i].read()

                if ret:
                    cell = cv2.resize(frame, (cell_w, cell_h))

                    # 🟢 camera label
                    cv2.putText(cell, f"Camera {i}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 0), 2)
                else:
                    # 🔴 no signal
                    cv2.putText(cell, "NOT DEFINED CAMERA", (20, cell_h//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0, 0, 255), 2)
            else:
                # 🔴 empty slot
                cv2.putText(cell, "NOT DEFINED CAMERA", (20, cell_h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255), 2)

            # 📦 put cell into canvas
            canvas[y1:y2, x1:x2] = cell

            # 🧱 BORDER around each cell
            cv2.rectangle(canvas, (x1, y1), (x2, y2),
                          (255, 255, 255), 2)

        cv2.imshow("CCTV", canvas)

        if cv2.waitKey(1) == 27:  # ESC
            break

    for cap in caps:
        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    starter()