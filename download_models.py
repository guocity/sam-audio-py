import os
import argparse
import torch
from sam_audio import SAMAudio, SAMAudioProcessor

def download_model(model_name):
    model_id = f"facebook/sam-audio-{model_name}"
    print(f"\n📥 Preparing to download: {model_id}")
    print("--------------------------------------------------")
    
    # Ensure online mode for this process
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"

    try:
        print(f"📦 Downloading {model_id} architecture and core weights...")
        # from_pretrained automatically downloads if not in cache
        # We load into CPU to avoid MPS/CUDA issues during just downloading
        model = SAMAudio.from_pretrained(model_id).to("cpu")
        processor = SAMAudioProcessor.from_pretrained(model_id)
        
        # Explicitly save to check if everything is okay
        print(f"✅ Successfully cached {model_id}")
        
    except Exception as e:
        print(f"❌ Failed to download {model_id}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM-Audio Model Downloader")
    parser.add_argument("models", nargs="*", default=["small"], choices=["small", "base", "large", "all"],
                        help="Model size: small, base, large, or all (default: small)")
    
    args = parser.parse_args()
    
    target_models = args.models
    if "all" in target_models:
        target_models = ["small", "base", "large"]
    
    print(f"🚀 Starting downloads for: {', '.join(target_models)}")
    
    for model in target_models:
        download_model(model)
        
    print("\n🎉 Done! Models are now available in your Hugging Face cache.")
    print("You can now run 'sam_audio_cli.py' in offline mode.")
