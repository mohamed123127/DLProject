import os
import cv2
import numpy as np
from tqdm import tqdm

# ==============================
# ⚙️ 3. Config
# ==============================
INPUT_DIR = "../resources/raw_dataset/first_dataset"       # original dataset
OUTPUT_DIR = "../resources/preprocessed_dataset/best_dataset"   # processed output

CLIP_LEN = 16
FRAME_SKIP = 4
IMG_SIZE = 224

CLASSES = ["normal", "shoplifting"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# 🎥 4. Extract frames
# ==============================
def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % FRAME_SKIP == 0:
            # Resize
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

            # Convert to grayscale
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            frames.append(frame)

        count += 1

    cap.release()
    return frames

# ==============================
# ✂️ 5. Create clips
# ==============================
def create_clips(frames, clip_len):
    clips = []

    if len(frames) < clip_len:
        # pad with last frame
        frames += [frames[-1]] * (clip_len - len(frames))

    for i in range(0, len(frames) - clip_len + 1, clip_len):
        clip = frames[i:i + clip_len]
        clips.append(clip)

    return clips

# ==============================
# 💾 6. Process dataset
# ==============================
def process_dataset(input_cls_path):
    for cls in CLASSES:
        input_cls_folder = os.path.join(input_cls_path, cls)
        output_cls_path = os.path.join(OUTPUT_DIR, cls)

        os.makedirs(output_cls_path, exist_ok=True)

        videos = os.listdir(input_cls_folder)

        for video_name in tqdm(videos, desc=f"Processing {cls}"):
            video_path = os.path.join(input_cls_folder, video_name)

            if not (video_name.endswith(".mp4") or video_name.endswith(".avi")):
                continue

            frames = extract_frames(video_path)

            if len(frames) == 0:
                continue

            clips = create_clips(frames, CLIP_LEN)

            for i, clip in enumerate(clips):
                clip = np.array(clip) / 255.0
                clip = np.expand_dims(clip, axis=0)

                save_name = f"{video_name}_clip{i}.npy"
                save_path = os.path.join(output_cls_path, save_name)

                np.save(save_path, clip)
# ==============================
# 🚀 7. Run preprocessing
# ==============================
process_dataset(INPUT_DIR)

print("✅ Preprocessing done!")