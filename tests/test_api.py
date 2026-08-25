import pytest
from fastapi.testclient import TestClient
from app.main import app
import numpy as np
import io
import wave

client = TestClient(app)

def create_dummy_wav():
    sr = 16000
    t = np.linspace(0, 1, sr, False)
    audio = np.sin(440 * 2 * np.pi * t)
    audio_bytes = np.int16(audio * 32767).tobytes()
    
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(audio_bytes)
    return buf.getvalue()

def test_analyze_endpoint():
    wav_bytes = create_dummy_wav()
    response = client.post("/analyze", files={"file": ("test.wav", wav_bytes, "audio/wav")})
    assert response.status_code == 200
    data = response.json()
    
    assert "contact_id" in data
    assert "gender" in data
    assert "prediction" in data["gender"]
    assert "confidence" in data["gender"]
    assert "age_bracket" in data
    assert "prediction" in data["age_bracket"]
    assert "confidence" in data["age_bracket"]
    assert "processing_ms" in data
    assert "audio_quality" in data
    assert data["audio_quality"] in ["good", "degraded", "insufficient"]