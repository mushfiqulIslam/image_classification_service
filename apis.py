
import os
from dotenv import load_dotenv
from flask_restful import Resource
from flask import request
from image_classification import ImageClassificationService

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH")
CLASS_NAMES = os.getenv("CLASS_NAMES").split(",")
THRESHOLD = 0.5

classifier = ImageClassificationService(MODEL_PATH, CLASS_NAMES)


class ClassifyFromURL(Resource):
    def post(self):
        try:
            data = request.get_json()
            if not data or 'image_url' not in data:
                return {'error': 'Missing image_url'}, 400
            
            if classifier.model is None:
                return {'error': 'Model not loaded'}, 503
            
            result, error = classifier.classify(data['image_url'], source_type='url')
            if error:
                return {'error': error}, 500
            
            return result, 200
            
        except Exception as e:
            return {'error': str(e)}, 500


class ClassifyFromBase64(Resource):
    def post(self):
        try:
            data = request.get_json()
            if not data or 'image_data' not in data:
                return {'error': 'Missing image_data'}, 400
            
            if classifier.model is None:
                return {'error': 'Model not loaded'}, 503
            
            result, error = classifier.classify(data['image_data'], source_type='base64')
            if error:
                return {'error': error}, 500
            
            return result, 200
            
        except Exception as e:
            return {'error': str(e)}, 500