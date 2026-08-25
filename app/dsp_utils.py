import numpy as np
import subprocess
import librosa
import io
import wave

def decode_audio_bytes(file_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    try:
        process = subprocess.Popen(
            ['ffmpeg', '-i', 'pipe:0', '-f', 'f32le', '-ac', '1', '-ar', str(target_sr), 'pipe:1'],
            stdin=subprocess.PIPE, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.DEVNULL
        )
        out, _ = process.communicate(input=file_bytes)
        if out and len(out) > 0:
            return np.frombuffer(out, dtype=np.float32)
    except Exception:
        pass

    try:
        buf = io.BytesIO(file_bytes)
        with wave.open(buf, 'rb') as wav_file:
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frame_rate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            
            raw_bytes = wav_file.readframes(n_frames)
            
            if sample_width == 2:
                data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            elif sample_width == 4:
                data = np.frombuffer(raw_bytes, dtype=np.float32)
            else:
                data = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
                
            if n_channels > 1:
                data = data.reshape(-1, n_channels).mean(axis=1)
                
            if frame_rate != target_sr:
                data = librosa.resample(data, orig_sr=frame_rate, target_sr=target_sr)
                
            return data
    except Exception:
        raise ValueError("Audio decoding failed.")

def extract_features_and_quality(y: np.ndarray, sr: int):
    rms = librosa.feature.rms(y=y)[0]
    mean_rms = float(np.mean(rms)) if len(rms) > 0 else 0.0
    noise_floor = float(np.min(rms)) + 1e-6 if len(rms) > 0 else 1e-6
    snr = 20 * np.log10(mean_rms / noise_floor) if mean_rms > 0 else 0.0
    
    pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
    f0_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if 50 < pitch < 400:
            f0_values.append(pitch)
            
    f0_median = float(np.median(f0_values)) if f0_values else 0.0
    
    if mean_rms < 0.001 or snr < 1.0:
        quality = "insufficient"
    elif snr < 6.0:
        quality = "degraded"
    else:
        quality = "good"
        
    return quality, f0_median