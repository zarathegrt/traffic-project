# detector.py
import cv2
from ultralytics import YOLO
import numpy as np
import os
import requests

class VehicleDetector:
    def __init__(self, model_name='yolov8n.pt'):
        self.model_name = model_name
        self.model = self._load_model()
        self.vehicle_classes = ['car', 'bus', 'truck', 'motorcycle', 'bicycle']
        
    def _download_model(self):
        """Download YOLOv8 model if not present"""
        if not os.path.exists(self.model_name):
            url = f"https://github.com/ultralytics/assets/releases/download/v0.0.0/{self.model_name}"
            try:
                response = requests.get(url, stream=True)
                with open(self.model_name, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded {self.model_name}")
            except Exception as e:
                print(f"Error downloading model: {e}")
                raise
    
    def _load_model(self):
        """Load YOLO model"""
        self._download_model()
        return YOLO(self.model_name)
    
    def detect_image(self, image):
        """Detect vehicles in image and return annotated image with count"""
        if isinstance(image, np.ndarray):
            img = image
        else:
            img = np.array(image)
        
        results = self.model(img, verbose=False)[0]
        
        vehicle_count = 0
        boxes = results.boxes
        
        if boxes is not None:
            for box in boxes:
                cls = int(box.cls[0])
                class_name = results.names[cls]
                
                if class_name in self.vehicle_classes:
                    vehicle_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(img, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.putText(img, f"Vehicles: {vehicle_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return img, vehicle_count
    
    def detect_frame(self, frame):
        """Detect vehicles in video frame"""
        return self.detect_image(frame)