# app/services/ensemble_service.py
"""
Multi-stage ensemble service for ultra-accurate component matching.
Combines CLIP, perceptual hashing, SSIM, histogram matching, and ORB features.
"""
import os
import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple
from skimage.metrics import structural_similarity as ssim
import imagehash

from config import DATA_DIR, IMG_SIZE
from services.index_service import get_index
from services.metadata_service import get_metadata
from models.clip_model import get_model


# ============== Stage 1: CLIP Semantic Search ==============

def clip_search(query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
    """
    Stage 1: Use existing CLIP embeddings for semantic search.
    Returns top_k candidates with similarity scores.
    """
    index = get_index()
    metadata = get_metadata()
    
    if index is None or not metadata:
        return []
    
    # Normalize query embedding
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    query_embedding = query_embedding.astype('float32').reshape(1, -1)
    
    # Search FAISS index
    distances, indices = index.search(query_embedding, min(top_k, len(metadata)))
    
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(metadata):
            # Convert L2 distance to similarity score (0-1)
            similarity = 1.0 / (1.0 + dist)
            results.append((metadata[idx]['filename'], similarity))
    
    return results


def get_clip_embedding(image_path: str) -> np.ndarray:
    """Generate CLIP embedding for an image using SentenceTransformer."""
    model = get_model()
    
    # SentenceTransformer CLIP handles image preprocessing internally
    image = Image.open(image_path).convert('RGB')
    
    # Use encode method with image input
    embedding = model.encode(image)
    
    return embedding.flatten()


# ============== Stage 2: Perceptual Hash Matching ==============

def compute_phash(image_path: str, hash_size: int = 16) -> Tuple[imagehash.ImageHash, imagehash.ImageHash, imagehash.ImageHash]:
    """Compute multiple perceptual hashes for an image."""
    img = Image.open(image_path).convert('RGB')
    
    phash = imagehash.phash(img, hash_size=hash_size)  # Perceptual hash
    dhash = imagehash.dhash(img, hash_size=hash_size)  # Difference hash
    ahash = imagehash.average_hash(img, hash_size=hash_size)  # Average hash
    
    return phash, dhash, ahash


def phash_similarity(hash1: Tuple, hash2: Tuple, max_distance: int = 64) -> float:
    """
    Compute similarity between two sets of hashes.
    Returns score from 0-1 (1 = identical).
    """
    # Average the similarity across all hash types
    phash_dist = hash1[0] - hash2[0]
    dhash_dist = hash1[1] - hash2[1]
    ahash_dist = hash1[2] - hash2[2]
    
    avg_dist = (phash_dist + dhash_dist + ahash_dist) / 3.0
    similarity = 1.0 - (avg_dist / max_distance)
    
    return max(0.0, min(1.0, similarity))


# ============== Stage 3: SSIM Structural Similarity ==============

def compute_ssim(img1_path: str, img2_path: str, target_size: Tuple[int, int] = (224, 224)) -> float:
    """
    Compute Structural Similarity Index between two images.
    Returns score from 0-1 (1 = identical).
    """
    # Load and resize images to same dimensions
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    
    if img1 is None or img2 is None:
        return 0.0
    
    img1 = cv2.resize(img1, target_size)
    img2 = cv2.resize(img2, target_size)
    
    # Convert to grayscale for SSIM
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # Compute SSIM
    score, _ = ssim(gray1, gray2, full=True)
    
    return max(0.0, min(1.0, score))


# ============== Stage 4: Color Histogram Matching ==============

def compute_histogram(image_path: str, bins: int = 64) -> np.ndarray:
    """Compute normalized color histogram for an image."""
    img = cv2.imread(image_path)
    if img is None:
        return np.zeros(bins * 3)
    
    # Compute histogram for each channel
    histograms = []
    for i in range(3):  # BGR channels
        hist = cv2.calcHist([img], [i], None, [bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        histograms.append(hist)
    
    return np.concatenate(histograms)


def histogram_similarity(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """
    Compute histogram correlation between two images.
    Returns score from 0-1 (1 = identical color distribution).
    """
    if len(hist1) == 0 or len(hist2) == 0:
        return 0.0
    
    # Use correlation method (returns -1 to 1, we normalize to 0-1)
    correlation = cv2.compareHist(
        hist1.astype('float32'), 
        hist2.astype('float32'), 
        cv2.HISTCMP_CORREL
    )
    
    # Normalize to 0-1 range
    return max(0.0, min(1.0, (correlation + 1.0) / 2.0))


# ============== Stage 5: ORB Feature Matching ==============

def compute_orb_features(image_path: str, max_features: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ORB keypoints and descriptors for an image."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None
    
    # Resize for consistency
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    # Create ORB detector
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(img, None)
    
    return keypoints, descriptors


def orb_similarity(desc1: np.ndarray, desc2: np.ndarray, ratio_threshold: float = 0.75) -> float:
    """
    Compute ORB feature matching similarity.
    Returns score from 0-1 based on good matches ratio.
    """
    if desc1 is None or desc2 is None:
        return 0.0
    
    if len(desc1) == 0 or len(desc2) == 0:
        return 0.0
    
    # Create BFMatcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    try:
        # Find matches using KNN
        matches = bf.knnMatch(desc1, desc2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for m in matches:
            if len(m) == 2 and m[0].distance < ratio_threshold * m[1].distance:
                good_matches.append(m[0])
        
        # Score based on ratio of good matches
        max_possible = min(len(desc1), len(desc2))
        if max_possible == 0:
            return 0.0
        
        score = len(good_matches) / max_possible
        return max(0.0, min(1.0, score))
    
    except Exception:
        return 0.0


# ============== Ensemble Pipeline ==============

# Ensemble weights (tuned for UI components)
# Ensemble weights (tuned for UI components)
# Histogram removed based on user feedback (color shouldn't matter)
WEIGHTS = {
    'clip': 0.40,      # Semantic understanding
    'phash': 0.25,     # Structural hash
    'ssim': 0.25,      # Pixel structure
    'orb': 0.10        # Local features
}


def ensemble_search(query_image_path: str, top_k: int = 5) -> List[Dict]:
    """
    Perform ultra-accurate ensemble search combining all stages.
    
    Args:
        query_image_path: Path to the query image
        top_k: Number of top results to return
        
    Returns:
        List of matches with detailed scores
    """
    results = []
    
    # Stage 1: CLIP semantic search - get top 10 candidates
    print("[Ensemble] Stage 1: CLIP semantic search...")
    query_embedding = get_clip_embedding(query_image_path)
    clip_candidates = clip_search(query_embedding, top_k=10)
    
    if not clip_candidates:
        return []
    
    # Precompute query features for other stages
    print("[Ensemble] Precomputing query features...")
    query_phash = compute_phash(query_image_path)
    # Histogram skipped based on user feedback
    _, query_orb_desc = compute_orb_features(query_image_path)
    
    # Score each candidate through all stages
    print("[Ensemble] Scoring candidates through all stages...")
    for filename, clip_score in clip_candidates:
        candidate_path = os.path.join(DATA_DIR, filename)
        
        if not os.path.exists(candidate_path):
            continue
        
        try:
            # Stage 2: Perceptual hash
            candidate_phash = compute_phash(candidate_path)
            phash_score = phash_similarity(query_phash, candidate_phash)
            
            # Stage 3: SSIM
            ssim_score = compute_ssim(query_image_path, candidate_path)
            
            # Stage 4: Histogram (Disabled)
            histogram_score = 0.0
            
            
            # Stage 5: ORB features
            _, candidate_orb_desc = compute_orb_features(candidate_path)
            orb_score = orb_similarity(query_orb_desc, candidate_orb_desc)
            
            # Compute weighted ensemble score
            ensemble_score = (
                WEIGHTS['clip'] * clip_score +
                WEIGHTS['phash'] * phash_score +
                WEIGHTS['ssim'] * ssim_score +
                WEIGHTS['orb'] * orb_score
            )
            
            results.append({
                'filename': filename,
                'ensemble_score': round(ensemble_score, 4),
                'scores': {
                    'clip': round(clip_score, 4),
                    'phash': round(phash_score, 4),
                    'ssim': round(ssim_score, 4),
                    'orb': round(orb_score, 4)
                },
                'confidence': _score_to_confidence(ensemble_score)
            })
            
        except Exception as e:
            print(f"[Ensemble] Error processing {filename}: {e}")
            continue
    
    # Sort by ensemble score and return top_k
    results.sort(key=lambda x: x['ensemble_score'], reverse=True)
    return results[:top_k]


def _score_to_confidence(score: float) -> str:
    """Convert numeric score to confidence level."""
    if score >= 0.85:
        return "VERY_HIGH"
    elif score >= 0.70:
        return "HIGH"
    elif score >= 0.55:
        return "MEDIUM"
    elif score >= 0.40:
        return "LOW"
    else:
        return "VERY_LOW"
