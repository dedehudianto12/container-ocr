# utils/config.py
from dotenv import load_dotenv
import os

load_dotenv()

OCR_MODEL_URL = os.getenv("OCR_MODEL_URL", "http://localhost:8500/ocr/predict")
USE_MOCK_MODEL = os.getenv("USE_MOCK_MODEL", "true").lower() in ("1","true","yes")
