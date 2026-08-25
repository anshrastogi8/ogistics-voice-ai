from fastapi import FastAPI
from app.api import router

app = FastAPI(
    title="Logistics Voice AI Backend",
    description="Infers caller attributes (gender, age) and audio quality from streaming audio.",
    version="1.0.0"
)

app.include_router(router)

@app.get("/health")
def health_check():
    return {"status": "healthy"}