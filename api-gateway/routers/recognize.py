from fastapi import APIRouter, UploadFile, Form, HTTPException
from services.license_service import validate_license
from services.model_service import send_to_model

router = APIRouter()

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

    # 2️⃣ Forward image to OCR model
    result = await send_to_model(image)

    return {
        "status": "done" if "result" in result else "error",
        "request_id": result["request_id"],
        "data": result.get("result"),
        "error": result.get("error")
    }
