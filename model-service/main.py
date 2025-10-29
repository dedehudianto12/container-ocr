from fastapi import FastAPI, UploadFile, File, HTTPException
import uuid
import os
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from inference import extract_container_numbers
from model_loader import load_yolo_model, load_ocr_model

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_PATH = "./best.pt"

# Global model instances
yolo_model = None
ocr_model = None
executor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    This is the modern way to handle startup/shutdown in FastAPI.
    """
    global yolo_model, ocr_model, executor
    
    # Startup
    try:
        logger.info("🚀 Starting model service...")
        logger.info("📦 Loading YOLO model... (this may take 30-60 seconds)")
        yolo_model = load_yolo_model(MODEL_PATH)
        logger.info("✅ YOLO model loaded successfully")
        
        logger.info("📦 Loading OCR model... (this may take 30-60 seconds)")
        ocr_model = load_ocr_model()
        logger.info("✅ OCR model loaded successfully")
        
        # Create thread pool for CPU-bound operations
        executor = ThreadPoolExecutor(max_workers=4)
        logger.info("✅ Thread pool created")
        
        logger.info("🎉 Model service is ready to handle requests!")
        
    except Exception as e:
        logger.error(f"❌ Failed to load models: {str(e)}")
        raise RuntimeError(f"Model loading failed: {str(e)}")
    
    yield  # Server runs here
    
    # Shutdown
    logger.info("🛑 Shutting down model service...")
    if executor:
        executor.shutdown(wait=True)
        logger.info("✅ Thread pool shut down")

app = FastAPI(
    title="Container Model Server",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Container Model Server",
        "status": "running",
        "models_loaded": yolo_model is not None and ocr_model is not None
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if yolo_model is None or ocr_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    return {
        "status": "healthy",
        "yolo_loaded": yolo_model is not None,
        "ocr_loaded": ocr_model is not None
    }

@app.post("/predict/")
async def predict_container(image: UploadFile = File(...)):
    """
    Predict container numbers from uploaded image.
    
    Returns:
        JSON with request_id and extracted text
    """
    # Check if models are loaded
    if yolo_model is None or ocr_model is None:
        raise HTTPException(
            status_code=503,
            detail="Models are still loading. Please try again in a few seconds."
        )
    
    # Validate file type
    if not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    request_id = str(uuid.uuid4())
    temp_path = os.path.join(UPLOAD_DIR, f"{request_id}_{image.filename}")
    
    try:
        # Read image bytes
        logger.info(f"📥 Processing request {request_id}")
        image_bytes = await image.read()
        
        # Save file in thread pool (non-blocking)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            executor,
            _save_image,
            temp_path,
            image_bytes
        )
        
        # Run inference in thread pool (CPU/GPU-bound task)
        logger.info(f"🔍 Running inference for {request_id}")
        result_text = await loop.run_in_executor(
            executor,
            extract_container_numbers,
            temp_path,
            yolo_model,
            ocr_model
        )
        
        logger.info(f"✅ Completed request {request_id}")
        
        return {
            "request_id": request_id,
            "result": result_text,
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"❌ Error processing request {request_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
        
    finally:
        # Cleanup: Remove temp file if it exists
        try:
            if os.path.exists(temp_path):
                await loop.run_in_executor(executor, os.remove, temp_path)
                logger.info(f"🗑️  Cleaned up temp file for {request_id}")
        except Exception as e:
            logger.warning(f"⚠️  Failed to cleanup temp file: {str(e)}")

def _save_image(path: str, data: bytes):
    """
    Helper function to save image in thread pool.
    This prevents blocking the async event loop.
    """
    with open(path, "wb") as f:
        f.write(data)

if __name__ == "__main__":
    import uvicorn
    
    # Run with single worker (models are already loaded in memory)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        log_level="info"
    )