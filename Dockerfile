FROM python:3.10-slim

# Install FFmpeg and system audio libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for build layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download model weights into container image during build
RUN python -c "from transformers import pipeline; pipeline('audio-classification', model='prithivMLmods/Common-Voice-Gender-Detection')"

# Copy application source code
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]