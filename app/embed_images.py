# app/embed_images.py
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch

# CONFIG - Use absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "../data/existing_components"))
OUT_EMB = os.path.normpath(os.path.join(BASE_DIR, "../data/image_embeddings.npy"))
OUT_NAMES = os.path.normpath(os.path.join(BASE_DIR, "../data/image_names.npy"))
MODEL_NAME = "clip-ViT-B-32"   # same as before

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
print(f"Data directory: {DATA_DIR}")
print(f"Output embeddings: {OUT_EMB}")

# Check if data directory exists
if not os.path.exists(DATA_DIR):
    print(f"ERROR: Data directory not found: {DATA_DIR}")
    exit(1)

# Load model
model = SentenceTransformer(MODEL_NAME)
model.to(device)

# Helper: consistent preprocessing resize (model expects 224x224 for CLIP ViT-B-32)
IMG_SIZE = 224

def preprocess_image_with_padding(image_path, target_size=224):
    """
    Advanced preprocessing with aspect ratio preservation and smart padding.
    Uses edge color blurring to avoid confusing CLIP with artificial white borders.
    """
    img = Image.open(image_path).convert("RGB")
    
    # Get original dimensions
    original_width, original_height = img.size
    
    # Calculate aspect ratio
    aspect_ratio = original_width / original_height
    
    # Resize while maintaining aspect ratio
    if aspect_ratio > 1:  # Wider than tall
        new_width = target_size
        new_height = int(target_size / aspect_ratio)
    else:  # Taller than wide
        new_height = target_size
        new_width = int(target_size * aspect_ratio)
    
    # Resize image with high-quality resampling
    img_resized = img.resize((new_width, new_height), Image.LANCZOS)
    
    # Use smart padding color (average of edge pixels)
    try:
        # Get edge pixels
        edge_pixels = []
        # Top and bottom edges
        for x in range(original_width):
            edge_pixels.append(img.getpixel((x, 0)))
            edge_pixels.append(img.getpixel((x, original_height - 1)))
        # Left and right edges
        for y in range(original_height):
            edge_pixels.append(img.getpixel((0, y)))
            edge_pixels.append(img.getpixel((original_width - 1, y)))
        
        # Calculate average color
        avg_r = int(sum(p[0] for p in edge_pixels) / len(edge_pixels))
        avg_g = int(sum(p[1] for p in edge_pixels) / len(edge_pixels))
        avg_b = int(sum(p[2] for p in edge_pixels) / len(edge_pixels))
        padding_color = (avg_r, avg_g, avg_b)
    except:
        # Fallback to light gray (less harsh than white)
        padding_color = (240, 240, 240)
    
    # Create canvas with smart padding color
    canvas = Image.new('RGB', (target_size, target_size), padding_color)
    
    # Calculate position to paste (center the image)
    paste_x = (target_size - new_width) // 2
    paste_y = (target_size - new_height) // 2
    
    # Paste resized image onto canvas
    canvas.paste(img_resized, (paste_x, paste_y))
    
    return canvas

paths = sorted([
    os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
])
print("Found images:", len(paths))

if len(paths) == 0:
    print("WARNING: No images found in data directory!")
    # Create empty arrays
    emb_matrix = np.zeros((0, 512), dtype="float32")
    np.save(OUT_EMB, emb_matrix)
    np.save(OUT_NAMES, np.array([]))
    print("Saved empty embeddings")
    exit(0)
embs = []
names = []

# Process in batches for speed & GPU stability
batch = []
batch_names = []
BATCH_SIZE = 16

def preprocess_image_with_padding(image_path, target_size=224):
    """
    Preprocess image with aspect ratio preservation using padding.
    This prevents distortion and improves CLIP accuracy.
    """
    img = Image.open(image_path).convert("RGB")
    
    # Get original dimensions
    original_width, original_height = img.size
    
    # Calculate aspect ratio
    aspect_ratio = original_width / original_height
    
    # Resize while maintaining aspect ratio
    if aspect_ratio > 1:  # Wider than tall
        new_width = target_size
        new_height = int(target_size / aspect_ratio)
    else:  # Taller than wide
        new_height = target_size
        new_width = int(target_size * aspect_ratio)
    
    # Resize image
    img_resized = img.resize((new_width, new_height), Image.LANCZOS)
    
    # Create a white canvas
    canvas = Image.new('RGB', (target_size, target_size), (255, 255, 255))
    
    # Calculate position to paste (center the image)
    paste_x = (target_size - new_width) // 2
    paste_y = (target_size - new_height) // 2
    
    # Paste resized image onto canvas
    canvas.paste(img_resized, (paste_x, paste_y))
    
    return canvas

def process_batch(batch, batch_names):
    imgs = []
    for p in batch:
        # Use smart padding instead of distorting resize
        img = preprocess_image_with_padding(p, IMG_SIZE)
        imgs.append(img)   # sentence-transformers CLIP accepts list of PIL Images
    # model.encode returns numpy array
    arr = model.encode(imgs, batch_size=len(imgs), convert_to_tensor=False, device=device)
    return arr

for p in tqdm(paths):
    batch.append(p)
    batch_names.append(os.path.basename(p))
    if len(batch) >= BATCH_SIZE:
        arr = process_batch(batch, batch_names)
        for i, emb in enumerate(arr):
            # L2-normalize
            norm = np.linalg.norm(emb)
            if norm == 0:
                emb = emb.astype("float32")
            else:
                emb = (emb / norm).astype("float32")
            embs.append(emb)
            names.append(batch_names[i])
        batch, batch_names = [], []

# Final small batch
if batch:
    arr = process_batch(batch, batch_names)
    for i, emb in enumerate(arr):
        norm = np.linalg.norm(emb)
        if norm == 0:
            emb = emb.astype("float32")
        else:
            emb = (emb / norm).astype("float32")
        embs.append(emb)
        names.append(batch_names[i])

# Stack into contiguous float32 array
emb_matrix = np.stack(embs).astype("float32")  # shape (N, D)
print("Emb matrix shape:", emb_matrix.shape)
np.save(OUT_EMB, emb_matrix)
np.save(OUT_NAMES, np.array(names))
print("Saved embeddings ->", OUT_EMB)
print("Saved names ->", OUT_NAMES)
