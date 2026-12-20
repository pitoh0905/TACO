"""Huan luyen YOLO tren du lieu TACO da chuyen. Chay:  py train_yolo.py"""
from ultralytics import YOLO

model = YOLO("yolov8n.pt")          # ban nho, nhe, hop may yeu
model.train(
    data="yolo_dataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,                        # giam xuong 4 neu bao het bo nho
    device="cpu",                   # co card NVIDIA thi doi thanh 0
    workers=2,
)
print(model.val(split="test"))       # danh gia tren tap test
