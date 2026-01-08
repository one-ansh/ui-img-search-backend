# app/models/clip_model.py
"""
CLIP Model Management Module.
Handles loading and managing the CLIP model for image embeddings.
"""
from sentence_transformers import SentenceTransformer
import torch
from config import MODEL_NAME

# Global model instance
model = None
device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """
    Load the CLIP model. Uses lazy loading - only loads once on first call.
    
    Returns:
        SentenceTransformer: Loaded CLIP model
        
    Raises:
        SystemExit: If model loading fails (e.g., no internet on first run)
    """
    global model
    if model is None:
        try:
            print("Loading SentenceTransformer model...")
            model = SentenceTransformer(MODEL_NAME)
            model.to(device)
            print(f"✅ Model loaded on {device}")
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            print("💡 Solution: Run with internet connection ONCE to download model")
            print(f"   Model will be cached at: ~/.cache/huggingface/")
            print(f"   Run: python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{MODEL_NAME}')\"")
            raise SystemExit("Model loading failed - see above for fix")
    return model


def get_device():
    """
    Get the device (CPU/CUDA) being used for model inference.
    
    Returns:
        str: Device name ('cuda' or 'cpu')
    """
    return device
