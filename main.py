from tools.webcam import open_webcam,start_webcam_detection
from tools.models import detect_and_read_text
from tools.drawer import alarm


def main():
    print("Starting webcam...")
    # open_webcam()
    # start_webcam_detection()
    # alarm()
    start_webcam_detection(0)
    print("Webcam closed.")

# Entry point
if __name__ == "__main__":
    main()