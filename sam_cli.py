#!/usr/bin/env python3
import os
import sys
import argparse
import torch
import torchaudio
import site
import math
import time
import threading
import warnings

# --- FIX: Suppress the specific Facebook Research deprecation warning ---
warnings.filterwarnings("ignore", message=".*weight_norm.*", category=FutureWarning)
# ----------------------------------------------------------------------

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

class StatusMonitor(threading.Thread):
    """Background thread to display elapsed time and memory usage."""
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.stop_event = threading.Event()
        self.start_time = time.time()
        self.peak_mem = 0.0
        self.progress_str = ""
        self.daemon = True

    def set_progress(self, current, total):
        self.progress_str = f"Chunk {current}/{total}"

    def run(self):
        spinner = ['|', '/', '-', '\\']
        idx = 0
        while not self.stop_event.is_set():
            elapsed = time.time() - self.start_time
            mem_str = "0.00 GB"
            
            if self.device.type == "mps":
                try:
                    curr = torch.mps.current_allocated_memory() / 1024**3
                    self.peak_mem = max(self.peak_mem, curr)
                    mem_str = f"{curr:.2f} GB"
                except: pass
            elif self.device.type == "cuda":
                curr = torch.cuda.memory_allocated() / 1024**3
                self.peak_mem = max(self.peak_mem, curr)
                mem_str = f"{curr:.2f} GB"

            status = f"{self.progress_str} | " if self.progress_str else ""
            sys.stdout.write(f"\r{spinner[idx]} Separating... [{status}Time: {elapsed:.1f}s | Memory: {mem_str}]   ")
            sys.stdout.flush()
            idx = (idx + 1) % len(spinner)
            time.sleep(0.2)

    def stop(self):
        self.stop_event.set()
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.flush()

def process_file(model, processor, audio_path, description, device, duration=None):
    # Constants for Chunking (Required to fix noise on >30s files)
    CHUNK_SIZE = 30.0  # Seconds
    OVERLAP_SIZE = 2.0  # Seconds

    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found - {audio_path}")
        return

    print(f"\n🎵 Processing: {os.path.basename(audio_path)}")
    print(f"💬 Prompt: \"{description}\"")
    
    waveform, sr = torchaudio.load(audio_path)
    
    # Mix to mono first
    if waveform.size(0) > 1:
        waveform = waveform.mean(0, keepdim=True)

    # Resample BEFORE trimming to maintain quality
    target_sr = processor.audio_sampling_rate
    if sr != target_sr:
        print(f"🔄 Resampling {sr}Hz -> {target_sr}Hz...")
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    
    # Trim duration
    if duration:
        print(f"⏱️  Duration Limit: {duration}s")
        max_frames = int(duration * sr)
        if waveform.size(-1) > max_frames:
            waveform = waveform[:, :max_frames]

    # Calculate Chunks
    total_samples = waveform.size(-1)
    chunk_samples = int(CHUNK_SIZE * sr)
    overlap_samples = int(OVERLAP_SIZE * sr)
    stride = chunk_samples - overlap_samples
    num_chunks = math.ceil((total_samples - overlap_samples) / stride) if total_samples > chunk_samples else 1
    
    # Output Buffers
    target_full = torch.zeros_like(waveform)
    residual_full = torch.zeros_like(waveform)
    weight_full = torch.zeros_like(waveform)
    fade_window = torch.linspace(0, 1, overlap_samples)

    monitor = StatusMonitor(device)
    monitor.start()
    overall_start = time.time()
    
    try:
        with torch.inference_mode():
            for i in range(num_chunks):
                monitor.set_progress(i + 1, num_chunks)
                
                start = i * stride
                end = min(start + chunk_samples, total_samples)
                chunk = waveform[:, start:end]
                
                # Pad if needed
                pad_size = 0
                if chunk.size(-1) < chunk_samples:
                    pad_size = chunk_samples - chunk.size(-1)
                    chunk = torch.nn.functional.pad(chunk, (0, pad_size))

                # Inference
                inputs = processor(audios=[chunk], descriptions=[description]).to(device)
                result = model.separate(inputs, predict_spans=True)
                
                t_chunk = result.target[0].cpu()
                r_chunk = result.residual[0].cpu()
                
                # Unpad
                if pad_size > 0:
                    t_chunk = t_chunk[..., :-pad_size]
                    r_chunk = r_chunk[..., :-pad_size]
                
                if t_chunk.ndim == 1: t_chunk = t_chunk.unsqueeze(0)
                if r_chunk.ndim == 1: r_chunk = r_chunk.unsqueeze(0)

                # Cross-Fade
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
                
                target_full[:, start:end] += t_chunk
                residual_full[:, start:end] += r_chunk
                weight_full[:, start:end] += w

    finally:
        monitor.stop()
        monitor.join()

    # Normalize weights
    target_full /= (weight_full + 1e-8)
    residual_full /= (weight_full + 1e-8)

    total_duration = time.time() - overall_start
    print(f"✅ Completed in {total_duration:.2f}s (Peak Memory: {monitor.peak_mem:.2f} GB)")
    
    # Save Files
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    suffix = f"_{int(duration)}s" if duration else ""
    out_target = f"{base_name}_target{suffix}.wav"
    out_residual = f"{base_name}_residual{suffix}.wav"
    
    torchaudio.save(out_target, target_full, sr)
    torchaudio.save(out_residual, residual_full, sr)
    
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
    
    print(f"🚀 Device: {device}")
    print(f"📦 Loading model: {model_id}...")
    
    model = SAMAudio.from_pretrained(model_id, visual_ranker=None, text_ranker=None).eval().to(device)
    processor = SAMAudioProcessor.from_pretrained(model_id)
    
    process_file(model, processor, args.file, args.description, device, duration=args.duration)

if __name__ == "__main__":
    main()