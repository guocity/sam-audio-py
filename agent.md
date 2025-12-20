# SAM Audio Setup (Mac M1/M2/M3)

This workflow sets up the environment to run SAM Audio on macOS with Apple Silicon (MPS) support. It handles the incompatible `xformers` and `decord` dependencies by installing stubs, allowing the script's internal patches to work.

## Prerequisites

- `uv` installed
- `office.wav` in the current directory (or another WAV file)

## Workflow

1.  **Run the Setup Script**
    The `setup.sh` script handles initializing the Python 3.12 environment, creating dependency stubs for Mac compatibility, and installing all dependencies.
    ```bash
    ./setup.sh
    ```

2.  **Run Sample**
    This script includes runtime patches to bypass the actual usage of `xformers` and uses MPS (GPU).
    ```bash
    .venv/bin/python sample.py
    ```

## Output
- `target.wav`: The extracted audio.
- `residual.wav`: The remaining audio.
