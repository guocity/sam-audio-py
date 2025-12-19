import os
import torch
import torchaudio
import time
import math
import argparse
from tqdm import tqdm
from sam_audio import SAMAudio, SAMAudioProcessor

# � CONFIGURATION
MODEL_ID = "facebook/sam-audio-small"
CHUNK_SIZE = 10.0  # Seconds
OVERLAP_SIZE = 2.0  # Seconds

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def load_model(model_id, device):
    print(f"📦 Loading model: {model_id}...")
    try:
        # Try loading offline first
        model = SAMAudio.from_pretrained(model_id, local_files_only=True).to(device).eval()
        processor = SAMAudioProcessor.from_pretrained(model_id, local_files_only=True)
        print("✅ Model loaded from local cache.")
    except Exception:
        print(f"📥 Model '{model_id}' not found locally. Downloading core components (excluding heavy extras)...")
        # Temporarily enable online mode
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        os.environ["HF_DATASETS_OFFLINE"] = "0"
        model = SAMAudio.from_pretrained(model_id).to(device).eval()
        processor = SAMAudioProcessor.from_pretrained(model_id)
        print("✅ Model downloaded and loaded.")
    
    return model, processor

def separate_chunk(model, processor, audio_tensor, description, device):
    """Separates a single chunk of audio."""
    # Ensure (Channels, Time) -> (1, Time)
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    if audio_tensor.size(0) > 1:
        audio_tensor = audio_tensor.mean(0, keepdim=True)
    
    inputs = processor(audios=[audio_tensor], descriptions=[description]).to(device)
    with torch.inference_mode():
        # predict_spans=False avoids downloading the span predictor model (~2GB)
        result = model.separate(inputs, predict_spans=False)
    
    return result.target[0].unsqueeze(0).cpu(), result.residual[0].unsqueeze(0).cpu()

def process_file(model, processor, audio_path, description, device, duration=None):
    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found - {audio_path}")
        return

    print(f"\n🎵 Processing: {os.path.basename(audio_path)}")
    print(f"💬 Prompt: \"{description}\"")
    if duration:
        print(f"⏱️  Duration Limit: {duration}s")
    
    # Load and Resample to 48kHz
    waveform, sr = torchaudio.load(audio_path)
    
    # ✂️ Slice if duration is set
    if duration:
        max_frames = int(duration * sr)
        if waveform.size(-1) > max_frames:
            waveform = waveform[:, :max_frames]

    if sr != 48000:
        print("🔄 Resampling to 48kHz...")
        waveform = torchaudio.functional.resample(waveform, sr, 48000)
        sr = 48000
    
    # Mono mix for processing
    if waveform.size(0) > 1:
        waveform_mono = waveform.mean(0, keepdim=True)
    else:
        waveform_mono = waveform

    total_samples = waveform_mono.size(-1)
    chunk_samples = int(CHUNK_SIZE * sr)
    overlap_samples = int(OVERLAP_SIZE * sr)
    stride = chunk_samples - overlap_samples
    
    # Output buffers
    target_full = torch.zeros_like(waveform_mono)
    residual_full = torch.zeros_like(waveform_mono)
    weight_full = torch.zeros_like(waveform_mono)
    
    fade_window = torch.linspace(0, 1, overlap_samples)
    num_chunks = math.ceil((total_samples - overlap_samples) / stride) if total_samples > overlap_samples else 1
    
    start_time = time.time()
    for i in tqdm(range(num_chunks), desc="Separating", unit="chunk"):
        start = i * stride
        end = min(start + chunk_samples, total_samples)
        
        chunk = waveform_mono[:, start:end]
        t_chunk, r_chunk = separate_chunk(model, processor, chunk, description, device)
        
        # Trim if needed (though inference usually matches input size)
        valid_len = end - start
        t_chunk = t_chunk[:, :valid_len]
        r_chunk = r_chunk[:, :valid_len]
        
        # Cross-fade weights
        current_weight = torch.ones_like(t_chunk)
        if i > 0: # Fade In
            current_weight[:, :overlap_samples] *= fade_window
        if i < num_chunks - 1 and end > start + stride: # Fade Out
            current_weight[:, -overlap_samples:] *= (1 - fade_window)
            
        target_full[:, start:end] += t_chunk * current_weight
        residual_full[:, start:end] += r_chunk * current_weight
        weight_full[:, start:end] += current_weight

    # Normalize
    target_full /= (weight_full + 1e-8)
    residual_full /= (weight_full + 1e-8)
    
    # Save Output
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    suffix = f"_{int(duration)}s" if duration else ""
    out_target = f"{base_name}_target{suffix}.wav"
    out_residual = f"{base_name}_residual{suffix}.wav"
    
    torchaudio.save(out_target, target_full, sr)
    torchaudio.save(out_residual, residual_full, sr)
    
    print(f"\n✅ Completed in {time.time() - start_time:.2f}s")
    print(f"📄 Target:   {os.path.abspath(out_target)}")
    print(f"📄 Background: {os.path.abspath(out_residual)}")

if __name__ == "__main__":
    # Ensure offline mode by default to prevent accidental massive downloads
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    parser = argparse.ArgumentParser(description="SAM-Audio Separator")
    parser.add_argument("file", nargs="?", default="station_piano.mp3", help="Path to audio file")
    parser.add_argument("description", nargs="?", default="A man playing piano, isolate piano", help="Text description for separation")
    parser.add_argument("--duration", type=float, default=None, help="Process only the first N seconds (for testing)")
    parser.add_argument("--model", type=str, default="small", choices=["small", "base", "large"], help="Model size: small, base, large")
    
    args = parser.parse_args()
    
    # Model Mapping
    model_id = f"facebook/sam-audio-{args.model}"
    
    device = get_device()
    print(f"🚀 Device: {device}")
    
    model, processor = load_model(model_id, device)
    process_file(model, processor, args.file, args.description, device, duration=args.duration)
