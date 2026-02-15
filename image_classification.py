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
    def __init__(self, model_path, class_names, img_size=(224, 224)):
        self.model = None
        self.model_path = model_path
        self.class_names = class_names
        self.img_size = img_size
        self.build_and_load_model()
    
    def build_model_architecture(self):
        print("\nBuilding model architecture...")
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )
        
        for layer in base_model.layers[:50]:
            layer.trainable = False
        
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        print(f"Architecture built: {len(model.layers)} layers")
        return model
    
    def build_and_load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Model file not found: {self.model_path}")
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        print(f"Loading model from: {self.model_path} as weights file")
        try:
            self.model = self.build_model_architecture()
            self.model.load_weights(self.model_path)
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            print("Model loaded successfully")
        except Exception as e:
            print(f"Method 3 failed: {str(e)[:100]}...")
            raise Exception(e)
    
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
            top_indices = np.argsort(predictions)[::-1][:3]
            
            results = []
            for idx in top_indices:
                results.append({
                    'label': self.class_names[idx],
                    'score': float(predictions[idx]),
                    'percentage': f"{predictions[idx]*100:.2f}%"
                })
            
            return {
                'predictions': results,
                'top_prediction': results[0]['label'],
                'confidence': results[0]['percentage']
            }, None
            
        except Exception as e:
            return None, str(e)