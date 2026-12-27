"""From the article https://www.johnmota.com/blogs/yolov8-nano-vs-faster-r-cnn-tested"""
from PIL import Image
from skimage import data

Image.fromarray(data.coffee()).save("table.jpg")  # or use your own photo

from ultralytics import YOLO

model = YOLO("yolov8n.pt")
result = model.predict("table.jpg", imgsz=640, conf=0.25)[0]

for box in result.boxes:
    print(model.names[int(box.cls)], round(float(box.conf), 2))
