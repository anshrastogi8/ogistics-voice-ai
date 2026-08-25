# Logistics Voice AI - Caller Attribute Inference Service

A low-latency backend service designed for logistics voice AI agents. It accepts raw or chunked audio streams, assesses audio quality under noisy real-world conditions, and estimates caller gender and age bracket without persisting caller audio.

## API Contract

`POST /analyze` (multipart file upload)

```json
{
  "contact_id": "ea704bc8-98d7-49d0-8e37-5789ce63d097",
  "gender": {
    "prediction": "male",
    "confidence": 0.95
  },
  "age_bracket": {
    "prediction": "18-30",
    "confidence": 0.65
  },
  "processing_ms": 142,
  "audio_quality": "good"
}