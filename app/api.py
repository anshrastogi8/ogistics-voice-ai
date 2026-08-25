from fastapi import APIRouter, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from app.pipeline import pipeline_instance
import logging
import traceback

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    try:
        audio_bytes = await file.read()
        return pipeline_instance.analyze(audio_bytes)
    except Exception as e:
        logger.error(f"Error processing audio: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Processing failed: {str(e)}")

@router.websocket("/ws/analyze")
async def websocket_analyze(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            result = pipeline_instance.analyze(data)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()