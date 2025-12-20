#!/usr/bin/env python3
import os
import sys
import argparse
import site
import time
import threading
from pathlib import Path
import contextlib
import warnings

# Suppress Python warnings (FutureWarning from torch.nn.utils.weight_norm)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="imagebind")


@contextlib.contextmanager
def suppress_stderr():
    """Temporarily redirect stderr to suppress C-level warnings during imports."""
    try:
        stderr_fd = sys.stderr.fileno()
        with open(os.devnull, 'w') as devnull:
            old_stderr = os.dup(stderr_fd)
            os.dup2(devnull.fileno(), stderr_fd)
            try:
                yield
            finally:
                os.dup2(old_stderr, stderr_fd)
                os.close(old_stderr)
    except:
        # If we can't redirect stderr, just yield
        yield


# Import torch and torchaudio (these trigger the ObjC warnings at C level)
import torch
import torchaudio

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
    """
    Background thread to display elapsed time and memory usage.
    """
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.stop_event = threading.Event()
        self.start_time = time.time()
        self.peak_mem = 0.0
        self.daemon = True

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

            sys.stdout.write(f"\r{spinner[idx]} Separating... [Time: {elapsed:.1f}s | Memory: {mem_str}]   ")
            sys.stdout.flush()
            idx = (idx + 1) % len(spinner)
            time.sleep(0.2)

    def stop(self):
        self.stop_event.set()
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.flush()

def process_file(model, processor, audio_path, description, device, duration=None):
    if not os.path.exists(audio_path):
        print(f"❌ Error: File not found - {audio_path}")
        return

    print(f"\n🎵 Processing: {os.path.basename(audio_path)}")
    print(f"💬 Prompt: \"{description}\"")
    
    waveform, sr = torchaudio.load(audio_path)
    
    # Convert to mono first
    if waveform.size(0) > 1:
        waveform = waveform.mean(0, keepdim=True)
    
    # Resample BEFORE trimming to maintain audio quality
    target_sr = processor.audio_sampling_rate
    if sr != target_sr:
        print(f"🔄 Resampling {sr}Hz -> {target_sr}Hz...")
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    
    # Trim duration AFTER resampling
    if duration:
        print(f"⏱️  Duration Limit: {duration}s")
        max_frames = int(duration * sr)
        if waveform.size(-1) > max_frames:
            waveform = waveform[:, :max_frames]

    # Inference Start
    monitor = StatusMonitor(device)
    monitor.start()
    
    # 1. Total Processing Time Tracking
    overall_start = time.time()
    
    try:
        inputs = processor(audios=[waveform], descriptions=[description]).to(device)
        with torch.inference_mode():
            # Standard prediction with spans enabled
            result = model.separate(inputs, predict_spans=True)
    finally:
        overall_end = time.time()
        monitor.stop()
        monitor.join()

    # 2. Display Total Time and Peak Memory
    total_duration = overall_end - overall_start
    print(f"✅ Completed in {total_duration:.2f}s (Peak Memory: {monitor.peak_mem:.2f} GB)")
    
    target_audio = result.target[0].cpu()
    residual_audio = result.residual[0].cpu()
    
    if target_audio.ndim == 1: target_audio = target_audio.unsqueeze(0)
    if residual_audio.ndim == 1: residual_audio = residual_audio.unsqueeze(0)

    # Filename Suffix Handling
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    suffix = f"_{int(duration)}s" if duration else ""
    out_target = f"{base_name}_target{suffix}.wav"
    out_residual = f"{base_name}_residual{suffix}.wav"
    
    torchaudio.save(out_target, target_audio, sr)
    torchaudio.save(out_residual, residual_audio, sr)
    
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
