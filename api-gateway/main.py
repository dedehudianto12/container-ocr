from fastapi import FastAPI
from routers import recognize

app = FastAPI(
    title="Container OCR API Gateway",
    description="API Gateway for container number recognition system",
    version="1.0.0"
)

# Register routes
app.include_router(recognize.router, prefix="/api/v1", tags=["Recognition"])

@app.get("/")
def root():
    return {"message": "Welcome to the Container OCR API Gateway"}  