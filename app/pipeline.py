import time
import uuid
import torch
import numpy as np
from transformers import pipeline
from app.dsp_utils import decode_audio_bytes, extract_features_and_quality

class InferencePipeline:
    def __init__(self):
        self.device = 0 if torch.cuda.is_available() else -1
        self.gender_pipe = pipeline(
            "audio-classification", 
            model="prithivMLmods/Common-Voice-Gender-Detection", 
            device=self.device
        )
        
    def estimate_age(self, f0_median: float, gender_pred: str) -> str:
        if f0_median == 0.0:
            return "unknown"
        if f0_median > 250:
            return "18-30"
            
        if gender_pred == "male":
            if f0_median < 110:
                return "60+"
            elif f0_median < 135:
                return "46-60"
            elif f0_median < 165:
                return "31-45"
            else:
                return "18-30"
        else:
            if f0_median < 175:
                return "60+"
            elif f0_median < 195:
                return "46-60"
            elif f0_median < 220:
                return "31-45"
            else:
                return "18-30"

    def analyze(self, audio_bytes: bytes) -> dict:
        start_time = time.time()
        contact_id = str(uuid.uuid4())
        
        y = decode_audio_bytes(audio_bytes, target_sr=16000)
        
        if len(y) == 0:
            elapsed_ms = int((time.time() - start_time) * 1000)
            return {
                "contact_id": contact_id,
                "gender": {"prediction": "unknown", "confidence": 0.0},
                "age_bracket": {"prediction": "unknown", "confidence": 0.0},
                "processing_ms": elapsed_ms,
                "audio_quality": "insufficient"
            }

        audio_quality, f0_median = extract_features_and_quality(y, 16000)
        
        # Ensure array is 1D float32 contiguous numpy array
        y_inputs = np.ascontiguousarray(y, dtype=np.float32)
        preds = self.gender_pipe(y_inputs)
        
        best_gender = max(preds, key=lambda x: x['score'])
        
        raw_label = str(best_gender['label']).lower()
        if "female" in raw_label:
            gender_pred = "female"
        elif "male" in raw_label:
            gender_pred = "male"
        else:
            gender_pred = "unknown"

        gender_conf = round(float(best_gender['score']), 2)
        age_pred = self.estimate_age(f0_median, gender_pred)
        age_conf = 0.65 if age_pred != "unknown" else 0.0
        
        elapsed_ms = int((time.time() - start_time) * 1000)
        
        return {
            "contact_id": contact_id,
            "gender": {
                "prediction": gender_pred,
                "confidence": gender_conf
            },
            "age_bracket": {
                "prediction": age_pred,
                "confidence": age_conf
            },
            "processing_ms": elapsed_ms,
            "audio_quality": audio_quality
        }

pipeline_instance = InferencePipeline()