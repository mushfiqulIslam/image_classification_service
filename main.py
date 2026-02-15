import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, jsonify
from flask_restful import Api
from apis import ClassifyFromURL, ClassifyFromBase64

app = Flask(__name__)
api = Api(app)


api.add_resource(ClassifyFromURL, '/classify/url')
api.add_resource(ClassifyFromBase64, '/classify/base64')

@app.route('/')
def index():
    return jsonify({
        'service': 'TIES4911 Task 4-3 Image Classification',
        'status': 'running',
        'endpoints': [
            'GET /',
            'GET /health',
            'GET /model/info',
            'POST /classify/url',
            'POST /classify/base64'
        ]
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)
