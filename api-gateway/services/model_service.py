# services/model_service.py
import uuid
import httpx
from datetime import datetime
import requests
from utils.config import OCR_MODEL_URL, USE_MOCK_MODEL

async def _call_remote_model(files):
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(OCR_MODEL_URL, files=files)
        resp.raise_for_status()
        return resp.json()

def _make_mock_response():
    # realistic mock response — change as needed
    return {
        "container_number": "MSCU1234567",
        "confidence": 0.95,
        "validation_level": 3,
        "ocr_time_ms": 120,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

async def send_to_model(image):
    request_id = str(uuid.uuid4())
    url = "http://127.0.0.1:8001/predict/"
    try:
        async with httpx.AsyncClient() as client:
            files = {"image": (image.filename, await image.read(), image.content_type)}
            response = requests.post(url, files=files, timeout=60)
            data = response.json()
        return {"request_id": request_id, "result": data["result"]}
    except Exception as e:
        return {"request_id": request_id, "error": str(e)}
