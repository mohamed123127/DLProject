from ultralytics import YOLO
import os

# مسار ملف البيانات
DATA_YAML = "data.yaml"

# اسم المشروع داخل مجلد runs/train
PROJECT_NAME = "algerian_grocery_detection"

# اختيار نموذج مسبق التدريب
MODEL_PRETRAINED = "yolov8n.pt"

# إعداد النموذج
model = YOLO(MODEL_PRETRAINED)

# بدء التدريب
results = model.train(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    batch=16,
    name=PROJECT_NAME,
    project="runs/train",
    exist_ok=True,
    device='cpu' # استخدم GPU إذا متوفر أو 'cpu' إذا بدون GPU
)

# طباعة مسار أفضل وزن تم حفظه
best_model_path = os.path.join("runs/train", PROJECT_NAME, "weights", "best.pt")
print("\nBest model saved at:", best_model_path)

# طباعة المقاييس بعد التدريب
metrics = results.metrics
print("\n======= Training Metrics =======")
for key, value in metrics.items():
    print(f"{key}: {value}")