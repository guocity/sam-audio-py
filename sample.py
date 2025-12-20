import os
import sys
import site
import subprocess
def patch_for_mac():
    """Patches perception-models to work on Mac ARM64 without xformers."""
    packages_dirs = site.getsitepackages()
    if hasattr(site, "getusersitepackages"):
        packages_dirs.append(site.getusersitepackages())
    
    for packages_dir in packages_dirs:
        core_path = os.path.join(packages_dir, "core")
        if os.path.exists(core_path):
            print(f"Applying Mac compatibility patches to: {core_path}...")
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
def main():
    # Set cache directories to prevent downloads in current folder
    import os
    os.environ["HF_HOME"] = os.path.expanduser("~/.cache/huggingface")
    os.environ["TORCH_HOME"] = os.path.expanduser("~/.cache/torch")
    
    patch_for_mac()
    try:
        from sam_audio import SAMAudio, SAMAudioProcessor
        import torchaudio
        import torch
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model_id = "facebook/sam-audio-small"
        
        print(f"Loading {model_id} on {device}...")
        model = SAMAudio.from_pretrained(model_id, visual_ranker=None, text_ranker=None).eval().to(device)
        processor = SAMAudioProcessor.from_pretrained(model_id)
        
        # NOTE: Provide your own WAV file here
        audio_file = "office.wav" 
        if not os.path.exists(audio_file):
            print(f"⚠️ {audio_file} not found. Please place a WAV file in this folder.")
            return
        print(f"Processing: {audio_file}...")
        batch = processor(audios=[audio_file], descriptions=["A person speaking"]).to(device)
        with torch.inference_mode():
            result = model.separate(batch, predict_spans=True)
        
        torchaudio.save("target.wav", result.target[0].cpu(), processor.audio_sampling_rate)
        torchaudio.save("residual.wav", result.residual[0].cpu(), processor.audio_sampling_rate)
        print("✨ Success! Saved target.wav and residual.wav")
    except Exception as e:
        print(f"Error: {e}")
if __name__ == "__main__":
    main()
