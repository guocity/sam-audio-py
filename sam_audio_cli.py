import os
import sys
import argparse
import torch
import torchaudio
import site
import math
import time
from tqdm import tqdm

def patch_for_mac():
    """Patches perception-models to work on Mac ARM64 without xformers."""
    # Add site-packages to search path for finding 'core'
    packages_dirs = site.getsitepackages()
    if hasattr(site, "getusersitepackages"):
        packages_dirs.append(site.getusersitepackages())
    
    for packages_dir in packages_dirs:
        core_path = os.path.join(packages_dir, "core")
        if os.path.exists(core_path):
            # print(f"Applying Mac compatibility patches to: {core_path}...")
            patch_configs = {
                "transformer.py": ('try:\n    from xformers.ops import AttentionBias, fmha\nexcept ImportError:\n    class AttentionBias: pass\n    fmha = None\nfrom core import probe\n', ["from xformers.ops import AttentionBias, fmha", "from core import probe"]),
                "probe.py": ('try:\n    from xformers.ops import fmha\nexcept ImportError:\n    fmha = None\n', ["from xformers.ops import fmha"]),
                "distributed.py": ('try:\n    import xformers.ops\nexcept ImportError:\n    class XFormersOps: pass\n    xformers = type("xformers", (), {"ops": XFormersOps})\n', ["import xformers.ops"]),
                "profiling.py": ('try:\n    import xformers.profiler\n    from xformers.profiler import MemSnapshotsProfiler, PyTorchProfiler\nexcept ImportError:\n    xformers = type("xformers", (), {"profiler": None})\n    class MemSnapshotsProfiler: pass\n    class PyTorchProfiler: pass\n', ["import xformers.profiler", "from xformers.profiler import MemSnapshotsProfiler, PyTorchProfiler"])
            }
            for filename, (patch, targets) in patch_configs.items():
                file_path = os.path.join(core_path, filename)
                if not os.path.exists(file_path): continue
                with open(file_path, "r") as f: content = f.read()
                
                # Check if already patched to avoid repeating (simple check)
                if "class AttentionBias: pass" in content and filename == "transformer.py":
                     continue

                import re
                content = re.sub(r"try:\s+(try:\s+)*from xformers.*?None\n", "", content, flags=re.DOTALL)
                content = re.sub(r"try:\s+(try:\s+)*import xformers.*?pass\n", "", content, flags=re.DOTALL)
                for target in targets: content = content.replace(target, "")
                lines = content.splitlines()
                idx = 0
                for i, line in enumerate(lines):
                    if line.startswith("import ") or line.startswith("from "):
                        idx = i
                        break
                lines.insert(idx, patch)
                with open(file_path, "w") as f: f.write("\n".join(lines) + "\n")
            return True
    return False

# Parameters for chunking
CHUNK_SIZE = 10.0  # Seconds
OVERLAP_SIZE = 2.0  # Seconds

def separate_chunk(model, processor, audio_tensor, description, device):
    """Separates a single chunk of audio."""
    # Ensure (1, Time)
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    # Run separation
    inputs = processor(audios=[audio_tensor], descriptions=[description]).to(device)
    with torch.inference_mode():
        # predict_spans=True is used in sample.py, but old CLI used False. 
        # sample.py works, so let's stick closer to safely working config. 
        # The user wanted what works in sample.py but CLI.
        # However, old CLI used chunking/overlap.
        result = model.separate(inputs, predict_spans=True)
    
    # The model returns a list of results. We take the first one.
    t = result.target[0].cpu()
    r = result.residual[0].cpu()
    
    # Ensure (Channels, Time) - usually (1, Time) for this model
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if r.ndim == 1:
        r = r.unsqueeze(0)
        
    return t, r

def process_file(model, processor, audio_path, description, device, duration=None):
    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found - {audio_path}")
        return

    print(f"\n🎵 Processing: {os.path.basename(audio_path)}")
    print(f"💬 Prompt: \"{description}\"")
    
    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    
    # Handle duration limit
    if duration:
        print(f"⏱️  Duration Limit: {duration}s")
        max_frames = int(duration * sr)
        if waveform.size(-1) > max_frames:
            waveform = waveform[:, :max_frames]

    # Resample if needed
    target_sr = processor.audio_sampling_rate
    if sr != target_sr:
        print(f"🔄 Resampling from {sr}Hz to {target_sr}Hz...")
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    
    # Mix to mono for processing if needed (model takes mono usually, but sample.py didn't enforce it explicitly before passing to processor)
    # The processor handles file paths or tensors. If passing tensor, ensuring mono is safer for the logic below.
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
    
    if total_samples <= chunk_samples:
        # Short file, just process at once
        print("⚡ Processing as single chunk...")
        t_chunk, r_chunk = separate_chunk(model, processor, waveform_mono, description, device)
        target_full = t_chunk
        residual_full = r_chunk
    else:
        num_chunks = math.ceil((total_samples - overlap_samples) / stride)
        start_time = time.time()
        
        for i in tqdm(range(num_chunks), desc="Separating", unit="chunk"):
            start = i * stride
            end = min(start + chunk_samples, total_samples)
            
            chunk = waveform_mono[:, start:end]
            
            # Padding if last chunk is too small? 
            # The model handles variable length usually, but let's just pass what we have.
            t_chunk, r_chunk = separate_chunk(model, processor, chunk, description, device)
            
            # Trim if model returned slightly different length (sometimes happens with padding/frame rounding)
            t_chunk = t_chunk[..., :chunk.size(-1)]
            r_chunk = r_chunk[..., :chunk.size(-1)]
            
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
        print(f"\n✅ Completed in {time.time() - start_time:.2f}s")

    # Save Output
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    suffix = f"_{int(duration)}s" if duration else ""
    out_target = f"{base_name}_target{suffix}.wav"
    out_residual = f"{base_name}_residual{suffix}.wav"
    
    torchaudio.save(out_target, target_full, sr)
    torchaudio.save(out_residual, residual_full, sr)
    
    print(f"📄 Target:   {os.path.abspath(out_target)}")
    print(f"📄 Background: {os.path.abspath(out_residual)}")

def main():
    # 0. Setup Environment
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
    os.environ["TORCH_HOME"] = os.path.expanduser("~/.cache/torch")
    
    # 1. Patch Mac
    patch_for_mac()
    
    # 2. Parse Args
    parser = argparse.ArgumentParser(description="SAM-Audio Separator CLI")
    parser.add_argument("file", nargs="?", default="office.wav", help="Path to input audio file")
    parser.add_argument("description", nargs="?", default="A person speaking", help="Text description to separate")
    parser.add_argument("--duration", "-d", type=float, default=None, help="Process only first N seconds")
    parser.add_argument("--model", "-m", type=str, default="small", choices=["small", "base", "large"], help="Model size identifier (e.g. 'small' for facebook/sam-audio-small)")
    
    args = parser.parse_args()
    
    # 3. Import SAM (deferred import after patch)
    try:
        from sam_audio import SAMAudio, SAMAudioProcessor
    except ImportError as e:
        print("❌ Could not import sam_audio. Make sure you are running in the correct environment.")
        print(f"Error: {e}")
        return

    # 4. Load Model
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = f"facebook/sam-audio-{args.model}"
    
    print(f"🚀 Device: {device}")
    print(f"📦 Loading model: {model_id}...")
    
    # Disable rankers to skip ImageBind dependency
    model = SAMAudio.from_pretrained(model_id, visual_ranker=None, text_ranker=None).eval().to(device)
    processor = SAMAudioProcessor.from_pretrained(model_id)
    
    # 5. Process
    process_file(model, processor, args.file, args.description, device, duration=args.duration)

if __name__ == "__main__":
    main()
