import base64
import json
import sys
from pathlib import Path

import requests


API_URL = "http://127.0.0.1:5000/classify/base64"
TIMEOUT = 30.0


def encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def main():
    if len(sys.argv) != 2:
        print("Usage: python call_api.py <image_path>")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Error: image not found: {image_path}")
        sys.exit(1)

    payload = {
        "image_data": encode_image_base64(image_path)
    }

    try:
        response = requests.post(
            API_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=TIMEOUT,
        )
    except requests.RequestException as e:
        print(f"Request failed: {e}")
        sys.exit(1)

    print(f"HTTP {response.status_code}")

    try:
        print(json.dumps(response.json(), indent=2))
    except ValueError:
        print(response.text)


if __name__ == "__main__":
    main()
