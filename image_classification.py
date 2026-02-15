import os
import cv2
import numpy as np
import urllib.request
import base64
from io import BytesIO
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models


class ImageClassificationService:
    def __init__(self, model_path, class_names, img_size=(224, 224), threshold=0.5):
        self.model = None
        self.model_path = model_path
        self.class_names = class_names
        self.img_size = img_size
        self.threshold = threshold
        if os.path.exists(model_path):
            self.load_model()
        else:
            print(f"Model not found at {model_path}")
    
    def load_model(self):
        try:
            self.model = keras.models.load_model(self.model_path, compile=False)
            self.model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['binary_accuracy']
            )
            
            print("Model loaded successfully")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            self.model = None
    
    def preprocess_image_from_url(self, url):
        try:
            resp = urllib.request.urlopen(url, timeout=10)
            image_data = np.asarray(bytearray(resp.read()), dtype="uint8")
            img = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)
            img = img.astype(np.float32) / 255.0
            return img
        except Exception as e:
            raise Exception(f"Error loading image from URL: {e}")
    
    def preprocess_image_from_base64(self, base64_string):
        try:
            if ',' in base64_string:
                base64_string = base64_string.split(',')[1]
            
            img_data = base64.b64decode(base64_string)
            img = Image.open(BytesIO(img_data))
            img = img.convert('RGB')
            img = img.resize(self.img_size)
            img = np.array(img).astype(np.float32) / 255.0
            return img
        except Exception as e:
            raise Exception(f"Error loading image from base64: {e}")
    
    def classify(self, image_source, source_type='url'):
        if self.model is None:
            return None, "Model not initialized"
        
        try:
            if source_type == 'url':
                img = self.preprocess_image_from_url(image_source)
            elif source_type == 'base64':
                img = self.preprocess_image_from_base64(image_source)
            else:
                return None, f"Unknown source type: {source_type}"
            
            img_batch = np.expand_dims(img, axis=0)
            predictions = self.model.predict(img_batch, verbose=0)[0]
            results = []
            for i, (label_name, score) in enumerate(zip(self.class_names, predictions)):
                results.append({
                    'label': label_name,
                    'score': float(score),
                    'percentage': f"{score*100:.2f}%",
                    'predicted': bool(score >= self.threshold)  # NEW
                })
            
            results = sorted(results, key=lambda x: x['score'], reverse=True)
            predicted_labels = [r['label'] for r in results if r['predicted']]
            
            return {
                'all_predictions': results,
                'predicted_labels': predicted_labels,
                'num_predicted': len(predicted_labels),
                'threshold': self.threshold
            }, None
            
        except Exception as e:
            return None, str(e)