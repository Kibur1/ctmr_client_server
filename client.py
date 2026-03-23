import requests
import json
import base64
from pathlib import Path

BASE_URL = "http://localhost:8888"
CCTA_ANALYZE_URL = f"{BASE_URL}/api/ccta/analyze"


def image_file_to_data_url(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    mime_type = "image/png"
    if suffix in [".jpg", ".jpeg"]:
        mime_type = "image/jpeg"
    elif suffix == ".png":
        mime_type = "image/png"

    with open(file_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def analyze_ccta(input_value: str, model: str = "nvidia/segformer-b0-finetuned-ade-512-512"):
    payload = {
        "input": input_value,
        "model": model,
        "encoding_format": "float"
    }

    response = requests.post(CCTA_ANALYZE_URL, json=payload, timeout=300)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    test_input = image_file_to_data_url("flower_door_plant.jpg")
    result = analyze_ccta(test_input)
    classes_present = result.get("data", {}).get("classes_present", [])
    print("Response:")
    print(json.dumps(classes_present, indent=2))