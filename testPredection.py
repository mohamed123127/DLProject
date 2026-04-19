import cv2
import torch
import torch.nn as nn
import numpy as np

# =========================
# 1. Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 2. Model (same as training)
# =========================
class SimpleI3D(nn.Module):
    def __init__(self):
        super(SimpleI3D, self).__init__()

        self.conv1 = nn.Conv3d(1, 32, 3, padding=1)
        self.pool1 = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(32, 64, 3, padding=1)
        self.pool2 = nn.MaxPool3d(2)

        self.conv3 = nn.Conv3d(64, 128, 3, padding=1)
        self.pool3 = nn.MaxPool3d(2)

        self.conv4 = nn.Conv3d(128, 256, 3, padding=1)
        self.pool4 = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool1(x)

        x = torch.relu(self.conv2(x))
        x = self.pool2(x)

        x = torch.relu(self.conv3(x))
        x = self.pool3(x)

        x = torch.relu(self.conv4(x))
        x = self.pool4(x)

        x = x.view(x.size(0), -1)
        return self.fc(x)


# =========================
# 3. Load model
# =========================
model = SimpleI3D().to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()


# =========================
# 4. Extract 2-second clip
# =========================
def extract_clip_from_frames(frames, start_idx, end_idx, size=(112, 112), num_frames=16):
    segment = frames[start_idx:end_idx]

    # resize + grayscale
    processed = []
    for f in segment:
        f = cv2.resize(f, size)
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        processed.append(f)

    if len(processed) == 0:
        return None

    # fix length to num_frames
    while len(processed) < num_frames:
        processed.append(processed[-1])

    processed = processed[:num_frames]

    clip = np.stack(processed) / 255.0
    clip = torch.tensor(clip, dtype=torch.float32)

    # (1, 1, T, H, W)
    clip = clip.unsqueeze(0).unsqueeze(0)

    return clip


# =========================
# 5. Predict per 2 seconds
# =========================
def predict_video_by_chunks(video_path, chunk_seconds=2):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()

    chunk_size = int(fps * chunk_seconds)

    classes = ["normal", "shoplifting"]

    results = []

    for start in range(0, len(frames), chunk_size):
        end = min(start + chunk_size, len(frames))

        clip = extract_clip_from_frames(frames, start, end)

        if clip is None:
            continue

        clip = clip.to(device)

        with torch.no_grad():
            output = model(clip)
            prob = torch.softmax(output, dim=1)

            pred = torch.argmax(prob, dim=1).item()
            conf = prob[0][pred].item()

        start_sec = start / fps
        end_sec = end / fps

        label = classes[pred]

        print("===================================")
        print(f"Time: {start_sec:.2f}s → {end_sec:.2f}s")
        print(f"Prediction: {label}")
        print(f"Confidence: {conf:.4f}")
        print("===================================")

        results.append((start_sec, end_sec, label, conf))

    return results


# =========================
# 6. RUN
# =========================
video_path = "22.mp4"

predict_video_by_chunks(video_path)