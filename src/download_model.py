"""
Download Qwen3-VL-8B-Instruct model weights and tokenizer from Hugging Face Hub.
Uses snapshot_download to store weights in Hugging Face cache with resume support.
"""
import sys
import time
from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

def download_model():
    print("=" * 65)
    print(f"Initiating download for: {MODEL_ID}")
    print("Files will be cached in standard Hugging Face directory (~/.cache/huggingface/hub)")
    print("Resume download is automatically enabled.")
    print("=" * 65)
    
    start_time = time.time()
    try:
        cached_path = snapshot_download(
            repo_id=MODEL_ID,
            repo_type="model",
            resume_download=True,
            max_workers=4,
        )
        elapsed = time.time() - start_time
        print("\n" + "=" * 65)
        print("DOWNLOAD COMPLETED SUCCESSFULLY!")
        print(f"Cached at: {cached_path}")
        print(f"Elapsed time: {elapsed / 60:.2f} minutes")
        print("=" * 65)
        return cached_path
    except Exception as e:
        print(f"\nError downloading model: {e}", file=sys.stderr)
        raise e

if __name__ == "__main__":
    download_model()

