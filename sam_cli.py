#!/usr/bin/env python3
import os
import sys
import argparse
import torch
import torchaudio
import site
import math
import time
import warnings

# --- Suppress specific warnings ---
warnings.filterwarnings("ignore", message=".*weight_norm.*", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def patch_for_mac():
    """Patches perception-models to work on Mac ARM64 without xformers."""
    packages_dirs = site.getsitepackages()
    if hasattr(site, "getusersitepackages"):
        packages_dirs.append(site.getusersitepackages())
    
    for packages_dir in packages_dirs:
        core_path = os.path.join(packages_dir, "core")
        if os.path.exists(core_path):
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
                if "class AttentionBias: pass" in content and filename == "transformer.py": continue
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

def print_progress(current, total, start_time, bar_length=30):
    """Displays a text-based progress bar with ETA."""
    percent = float(current) * 100 / total
    arrow = '=' * int(percent / 100 * bar_length - 1) + '>'
    spaces = ' ' * (bar_length - len(arrow))
    
    elapsed = time.time() - start_time
    if current > 0:
        eta = (elapsed / current) * (total - current)
        eta_str = f"{int(eta)}s"
    else:
        eta_str = "?"

    sys.stdout.write(f"\rProgress: [{arrow}{spaces}] {int(percent)}% | Chunk {current}/{total} | ETA: {eta_str} ")
    sys.stdout.flush()

def process_file(model, processor, audio_path, description, device, duration=None):
    # --- CONFIGURATION ---
    CHUNK_SIZE = 30.0   # 30 Seconds per chunk
    OVERLAP_SIZE = 2.0  # 2 Seconds overlap
    # ---------------------

    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found - {audio_path}")
        return

    print(f"\n🎵 Processing: {os.path.basename(audio_path)}")
    print(f"💬 Prompt: \"{description}\"")
    
    # 1. Load Audio
    waveform, sr = torchaudio.load(audio_path)
    if waveform.size(0) > 1:
        waveform = waveform.mean(0, keepdim=True)

    # 2. Resample
    target_sr = processor.audio_sampling_rate
    if sr != target_sr:
        print(f"🔄 Resampling {sr}Hz -> {target_sr}Hz...")
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    
    # 3. Trim Duration
    if duration:
        print(f"⏱️  Duration Limit: {duration}s")
        max_frames = int(duration * sr)
        if waveform.size(-1) > max_frames:
            waveform = waveform[:, :max_frames]

    # 4. Setup Chunks
    total_samples = waveform.size(-1)
    chunk_samples = int(CHUNK_SIZE * sr)
    overlap_samples = int(OVERLAP_SIZE * sr)
    stride = chunk_samples - overlap_samples
    num_chunks = math.ceil((total_samples - overlap_samples) / stride) if total_samples > chunk_samples else 1
    
    # 5. Output Buffers
    target_full = torch.zeros_like(waveform)
    residual_full = torch.zeros_like(waveform)
    weight_full = torch.zeros_like(waveform)
    fade_window = torch.linspace(0, 1, overlap_samples)

    # 6. File Names
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    suffix = f"_{int(duration)}s" if duration else ""
    out_target = f"{base_name}_target{suffix}.wav"
    out_residual = f"{base_name}_residual{suffix}.wav"

    print(f"⚡ Starting separation ({num_chunks} chunks)...")
    start_time = time.time()
    
    try:
        with torch.inference_mode():
            for i in range(num_chunks):
                # A. Extract Chunk
                start = i * stride
                end = min(start + chunk_samples, total_samples)
                chunk = waveform[:, start:end]
                
                # Pad last chunk if needed
                pad_size = 0
                if chunk.size(-1) < chunk_samples:
                    pad_size = chunk_samples - chunk.size(-1)
                    chunk = torch.nn.functional.pad(chunk, (0, pad_size))

                # B. Inference
                inputs = processor(audios=[chunk], descriptions=[description]).to(device)
                result = model.separate(inputs, predict_spans=True)
                
                # C. Post-Process Chunk
                t_chunk = result.target[0].cpu()
                r_chunk = result.residual[0].cpu()
                
                if pad_size > 0:
                    t_chunk = t_chunk[..., :-pad_size]
                    r_chunk = r_chunk[..., :-pad_size]
                
                if t_chunk.ndim == 1: t_chunk = t_chunk.unsqueeze(0)
                if r_chunk.ndim == 1: r_chunk = r_chunk.unsqueeze(0)

                # D. Cross-Fade
                chunk_len = end - start
                w = torch.ones(chunk_len)
                
                if i > 0: 
                    w[:overlap_samples] *= fade_window
                    t_chunk[..., :overlap_samples] *= fade_window
                    r_chunk[..., :overlap_samples] *= fade_window
                
                if i < num_chunks - 1 and chunk_len > overlap_samples:
                    w[-overlap_samples:] *= (1 - fade_window)
                    t_chunk[..., -overlap_samples:] *= (1 - fade_window)
                    r_chunk[..., -overlap_samples:] *= (1 - fade_window)
                
                # E. Accumulate
                target_full[:, start:end] += t_chunk
                residual_full[:, start:end] += r_chunk
                weight_full[:, start:end] += w

                # F. Intermediate Save (Normalize current buffer and save)
                # We use a temporary view so we don't disrupt the accumulation
                curr_target = target_full / (weight_full + 1e-8)
                curr_residual = residual_full / (weight_full + 1e-8)
                
                torchaudio.save(out_target, curr_target, sr)
                torchaudio.save(out_residual, curr_residual, sr)

                # Update Progress
                print_progress(i + 1, num_chunks, start_time)

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted! Saving progress...")
    
    # Final Save (Just to be sure)
    target_full /= (weight_full + 1e-8)
    residual_full /= (weight_full + 1e-8)
    
    torchaudio.save(out_target, target_full, sr)
    torchaudio.save(out_residual, residual_full, sr)
    
    total_time = time.time() - start_time
    print(f"\n✅ Completed in {total_time:.2f}s")
    print(f"📄 Target:     {os.path.abspath(out_target)}")
    print(f"📄 Background: {os.path.abspath(out_residual)}")

def main():
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
    os.environ["TORCH_HOME"] = os.path.expanduser("~/.cache/torch")
    
    patch_for_mac()
    
    parser = argparse.ArgumentParser(description="SAM-Audio Separator CLI")
    parser.add_argument("file", nargs="?", default="office.wav")
    parser.add_argument("description", nargs="?", default="A person speaking")
    parser.add_argument("--duration", "-d", type=float, default=None)
    parser.add_argument("--model", "-m", type=str, default="small", choices=["small", "base", "large"])
    
    args = parser.parse_args()
    
    try:
        from sam_audio import SAMAudio, SAMAudioProcessor
    except ImportError:
        print("❌ Could not import sam_audio.")
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = f"facebook/sam-audio-{args.model}"
    
    print(f"🚀 Device: {device} | Model: {model_id}")
    
    model = SAMAudio.from_pretrained(model_id, visual_ranker=None, text_ranker=None).eval().to(device)
    processor = SAMAudioProcessor.from_pretrained(model_id)
    
    process_file(model, processor, args.file, args.description, device, duration=args.duration)

if __name__ == "__main__":
    main()