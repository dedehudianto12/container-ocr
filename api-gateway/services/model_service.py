# services/model_service.py
import uuid
import httpx
from datetime import datetime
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

async def send_to_model(image_file):
    """
    Sends image_file (UploadFile) to model. If USE_MOCK_MODEL is True,
    returns a mocked OCR result immediately.
    Returns dict: {"request_id": str, "result": {...}} or {"request_id": str, "error": "..."}
    """
    request_id = str(uuid.uuid4())

    # If no image was provided, return error
    if image_file is None:
        return {"request_id": request_id, "error": "No image provided"}

    # Mock mode: return immediately with a realistic payload
    if USE_MOCK_MODEL:
        return {"request_id": request_id, "result": _make_mock_response()}

    # Normal mode: forward to real model service
    try:
        # read file content once and send
        content = await image_file.read()
        files = {"image": (image_file.filename, content, image_file.content_type)}
        result = await _call_remote_model(files)
        return {"request_id": request_id, "result": result}
    except Exception as e:
        return {"request_id": request_id, "error": str(e)}
