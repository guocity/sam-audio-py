# SAM-Audio Audio Separator (Mac M1/M2/M3 Optimized)

A simple, standalone Python tool to separate audio using Meta's `facebook/sam-audio-small` model. This setup is optimized for Apple Silicon (Mac M1/M2/M3).

## 🚀 Setup

1.  **Prerequisites**: Ensure you have [uv](https://github.com/astral-sh/uv) installed (`brew install uv`).
2.  **Setup Environment**:
    ```bash
    uv venv
    source .venv/bin/activate
    uv pip install -r requirements.txt
    uv pip install --no-deps git+https://github.com/facebookresearch/sam-audio.git git+https://github.com/facebookresearch/perception_models@unpin-deps git+https://github.com/facebookresearch/dacvae.git
    ```

## 📥 Download Models
You can pre-download any or all models (small, base, large) to your local cache:

```bash
# Download only small (default)
python download_models.py small

# Download all versions (Warning: ~15GB total)
python download_models.py all
```

## 🎵 Usage

Run the script from your terminal:

```bash
# Standard usage (small model)
python sam_audio_cli.py <input_audio_file> "<description_prompt>"

# Specify model size (small, base, large)
python sam_audio_cli.py <input_audio_file> "<description_prompt>" --model base
```

### Options
The script automatically:
*   Uses **MPS (Metal Performance Shaders)** for acceleration on Mac.
*   Downloads only the **core model** (~5GB) on the first run (skipping unnecessary 10GB+ extras).
*   Processes audio in **10-second chunks** with cross-fading for high quality on long files.
*   Saves outputs as:
    *   `filename_target.wav` (The separated audio)
    *   `filename_residual.wav` (The background/remaining audio)

## 📁 Files
*   `separate_audio.py`: The main script.
*   `requirements.txt`: List of dependencies.
