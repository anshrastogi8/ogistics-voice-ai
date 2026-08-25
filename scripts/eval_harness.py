import os
import time
import requests
import wave
import numpy as np

def ensure_sample_wav(file_path: str):
    if os.path.exists(file_path):
        os.remove(file_path)
        
    sr = 16000
    t = np.linspace(0, 2, sr * 2, False)
    tone = np.sin(220 * 2 * np.pi * t) + 0.5 * np.sin(440 * 2 * np.pi * t)
    audio_bytes = np.int16(tone * 16384).tobytes()
    
    with wave.open(file_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(audio_bytes)

def run_eval():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "sample.wav")
    ensure_sample_wav(file_path)
    
    url = "http://localhost:8000/analyze"
    print(f"Evaluating endpoint: {url} with file: {file_path}")
    
    try:
        with open(file_path, "rb") as f:
            start = time.time()
            response = requests.post(url, files={"file": ("sample.wav", f, "audio/wav")})
            latency = (time.time() - start) * 1000
            
        if response.status_code == 200:
            print(f"Success! Latency: {latency:.2f}ms")
            print(response.json())
        else:
            print(f"Failed ({response.status_code}): {response.text}")
    except Exception as e:
        print(f"Error connecting to server: {e}")

if __name__ == "__main__":
    run_eval()