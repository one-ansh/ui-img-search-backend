# app/services/embedding_service.py
"""
Embedding Service Module.
Handles image embedding generation using CLIP model.
"""
import numpy as np
from models.clip_model import load_model, get_device
from utils.image_preprocessing import preprocess_image_with_padding
from config import IMG_SIZE


def embed_image(image_path):
    """
    Generate CLIP embedding for a single image.
    Uses smart padding instead of distorting resize.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        np.ndarray: Normalized embedding vector (float32)
    """
    # Use smart padding instead of distorting resize
    img = preprocess_image_with_padding(image_path, IMG_SIZE)
    m = load_model()
    q = m.encode([img], convert_to_tensor=False, device=get_device())
    q = np.asarray(q, dtype="float32")
    # normalize
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    norm[norm==0] = 1.0
    q = q / norm
    return q


def embed_image_with_text(image_path, text_description=None, text_weight=0.15):
    """
    IMPROVEMENT 2: Multimodal embedding (Image + Text fusion)
    Combines visual embedding with text description for better accuracy.
    
    Args:
        image_path (str): Path to image file
        text_description (str, optional): Text description (e.g., "loan summary calculator")
        text_weight (float): How much to weight text vs image (0.0 = only image, 1.0 = only text)
    
    Returns:
        np.ndarray: Combined normalized embedding
    """
    m = load_model()
    device = get_device()
    
    # Get image embedding
    img = preprocess_image_with_padding(image_path, IMG_SIZE)
    img_emb = m.encode([img], convert_to_tensor=False, device=device)
    img_emb = np.asarray(img_emb, dtype="float32")
    
    # Normalize image embedding
    norm = np.linalg.norm(img_emb, axis=1, keepdims=True)
    norm[norm==0] = 1.0
    img_emb = img_emb / norm
    
    # If text provided, fuse with image embedding
    if text_description and text_description.strip():
        text_emb = m.encode([text_description], convert_to_tensor=False, device=device)
        text_emb = np.asarray(text_emb, dtype="float32")
        
        # Normalize text embedding
        norm = np.linalg.norm(text_emb, axis=1, keepdims=True)
        norm[norm==0] = 1.0
        text_emb = text_emb / norm
        
        # Weighted fusion: mostly image, slight text boost
        combined = (1.0 - text_weight) * img_emb + text_weight * text_emb
        
        # Re-normalize combined embedding
        norm = np.linalg.norm(combined, axis=1, keepdims=True)
        norm[norm==0] = 1.0
        combined = combined / norm
        
        return combined
    
    return img_emb
