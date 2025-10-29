from fastapi import APIRouter, UploadFile, Form, HTTPException
import httpx
import uuid
from services.license_service import validate_license

router = APIRouter()

MODEL_SERVICE_URL = "http://127.0.0.1:8001/predict/"

@router.post("/recognize/")
async def recognize_container(
    client_id: str = Form(...),
    api_key: str = Form(...),
    image: UploadFile = None
):

    # 1️⃣ Validate license
    valid, message = validate_license(client_id, api_key)
    if not valid:
        raise HTTPException(status_code=403, detail=message)

    # 2️⃣ Prepare request to model service
    try:
        files = {"image": (image.filename, await image.read(), image.content_type)}
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(MODEL_SERVICE_URL, files=files)
        print(response)
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail="Model service error")

        result = response.json()

    except Exception as e:
        print("❌ Model service error:", e)
        raise HTTPException(status_code=500, detail=str(e))

    # 3️⃣ Return result to client
    return {
        "status": "done" if result.get("result") else "error",
        "request_id": str(uuid.uuid4()),
        "data": result.get("result"),
        "error": result.get("error")
    }
