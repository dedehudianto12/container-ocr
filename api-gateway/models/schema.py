from pydantic import BaseModel

class OCRResponse(BaseModel):
    container_number: str
    confidence: float
    timestamp: str

class RecognitionResult(BaseModel):
    request_id: str
    status: str
    data: OCRResponse | None
    error: str | None
