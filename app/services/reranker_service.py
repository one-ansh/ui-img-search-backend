# app/services/reranker_service.py
"""
Enhanced Reranker Service Module.
Implements multi-stage reranking with ensemble scoring for production-grade accuracy.

Improvements:
1. Multi-crop embedding - Encodes multiple crops/views of each image
2. Histogram similarity - Compares color distributions
3. Structural similarity - Compares image structure
4. Ensemble scoring - Combines multiple scores for robust ranking
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from models.clip_model import load_model, get_device
from utils.image_preprocessing import preprocess_image_with_padding
from config import DATA_DIR, IMG_SIZE


def compute_histogram_similarity(img1_path, img2_path, bins=64):
    """
    Compute color histogram similarity between two images.
    Useful for catching color distribution matches that CLIP might miss.
    
    Returns:
        float: Similarity score (0.0 to 1.0)
    """
    try:
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        
        # Resize to same size for fair comparison
        img1 = img1.resize((224, 224))
        img2 = img2.resize((224, 224))
        
        # Convert to numpy
        arr1 = np.array(img1)
        arr2 = np.array(img2)
        
        # Compute histograms for each channel
        similarities = []
        for channel in range(3):
            hist1, _ = np.histogram(arr1[:, :, channel].flatten(), bins=bins, range=(0, 256))
            hist2, _ = np.histogram(arr2[:, :, channel].flatten(), bins=bins, range=(0, 256))
            
            # Normalize histograms
            hist1 = hist1.astype(float) / (hist1.sum() + 1e-8)
            hist2 = hist2.astype(float) / (hist2.sum() + 1e-8)
            
            # Compute intersection (Bhattacharyya-like)
            similarity = np.sum(np.sqrt(hist1 * hist2))
            similarities.append(similarity)
        
        return float(np.mean(similarities))
    except Exception as e:
        print(f"[Reranker] Histogram error: {e}")
        return 0.5


def compute_structural_similarity(img1_path, img2_path):
    """
    Compute structural similarity using edge detection.
    Compares the structural layout of two images.
    
    Returns:
        float: Similarity score (0.0 to 1.0)
    """
    try:
        from PIL import ImageFilter
        
        img1 = Image.open(img1_path).convert('L').resize((112, 112))
        img2 = Image.open(img2_path).convert('L').resize((112, 112))
        
        # Apply edge detection
        edges1 = img1.filter(ImageFilter.FIND_EDGES)
        edges2 = img2.filter(ImageFilter.FIND_EDGES)
        
        # Convert to numpy and normalize
        arr1 = np.array(edges1).flatten() / 255.0
        arr2 = np.array(edges2).flatten() / 255.0
        
        # Compute cosine similarity of edge patterns
        dot_product = np.dot(arr1, arr2)
        norm1 = np.linalg.norm(arr1) + 1e-8
        norm2 = np.linalg.norm(arr2) + 1e-8
        
        similarity = dot_product / (norm1 * norm2)
        return float((similarity + 1.0) / 2.0)  # Normalize to 0-1
    except Exception as e:
        print(f"[Reranker] Structural error: {e}")
        return 0.5


def compute_multi_crop_clip_score(query_image_path, candidate_image_path):
    """
    Enhanced CLIP scoring with multiple crops for better accuracy.
    Uses center crop + 4 corner crops + full image for ensemble.
    
    Returns:
        float: Average similarity score across all crops (0.0 to 1.0)
    """
    m = load_model()
    device = get_device()
    
    try:
        # Load original images
        query_img_orig = Image.open(query_image_path).convert('RGB')
        candidate_img_orig = Image.open(candidate_image_path).convert('RGB')
        
        # Define crop functions
        def get_crops(img, size=224):
            """Get 5 crops: center + 4 corners"""
            w, h = img.size
            crops = []
            
            # Center crop
            left = (w - size) // 2
            top = (h - size) // 2
            center = img.crop((left, top, left + size, top + size)) if w >= size and h >= size else img.resize((size, size))
            crops.append(center)
            
            # Full image resized
            crops.append(img.resize((size, size)))
            
            # If image is large enough, add corner crops
            if w >= size and h >= size:
                # Top-left
                crops.append(img.crop((0, 0, size, size)))
                # Top-right
                crops.append(img.crop((w - size, 0, w, size)))
                # Bottom-left
                crops.append(img.crop((0, h - size, size, h)))
                # Bottom-right
                crops.append(img.crop((w - size, h - size, w, h)))
            
            return crops
        
        query_crops = get_crops(query_img_orig, IMG_SIZE)
        candidate_crops = get_crops(candidate_img_orig, IMG_SIZE)
        
        # Also add preprocessed versions (with padding)
        query_preprocessed = preprocess_image_with_padding(query_image_path, IMG_SIZE)
        candidate_preprocessed = preprocess_image_with_padding(candidate_image_path, IMG_SIZE)
        query_crops.append(query_preprocessed)
        candidate_crops.append(candidate_preprocessed)
        
        # Encode all crops
        all_query_crops = query_crops
        all_candidate_crops = candidate_crops
        
        # Encode query crops
        query_embeddings = m.encode(all_query_crops, convert_to_tensor=True, device=device)
        candidate_embeddings = m.encode(all_candidate_crops, convert_to_tensor=True, device=device)
        
        # Compute pairwise similarities (for matching crops)
        n_query = min(len(query_crops), len(candidate_crops))
        
        similarities = []
        for i in range(n_query):
            q_emb = query_embeddings[i].unsqueeze(0)
            c_emb = candidate_embeddings[i].unsqueeze(0)
            sim = F.cosine_similarity(q_emb, c_emb, dim=1).item()
            similarities.append(sim)
        
        # Also compute cross-similarities (query center vs all candidate crops)
        query_center = query_embeddings[0].unsqueeze(0)
        for i in range(len(candidate_embeddings)):
            c_emb = candidate_embeddings[i].unsqueeze(0)
            sim = F.cosine_similarity(query_center, c_emb, dim=1).item()
            similarities.append(sim)
        
        # Return max similarity (best matching crop pair)
        max_sim = max(similarities)
        avg_sim = np.mean(similarities)
        
        # Weighted combination: favor max but consider average
        combined = 0.7 * max_sim + 0.3 * avg_sim
        
        # Normalize to 0-1
        normalized = (combined + 1.0) / 2.0
        
        return float(normalized)
        
    except Exception as e:
        print(f"[Reranker] Multi-crop error: {e}")
        # Fallback to simple scoring
        return compute_simple_clip_score(query_image_path, candidate_image_path)


def compute_simple_clip_score(query_image_path, candidate_image_path):
    """
    Simple CLIP scoring (fallback method).
    """
    m = load_model()
    device = get_device()
    
    query_img = preprocess_image_with_padding(query_image_path, IMG_SIZE)
    candidate_img = preprocess_image_with_padding(candidate_image_path, IMG_SIZE)
    
    embeddings = m.encode([query_img, candidate_img], convert_to_tensor=True, device=device)
    
    query_emb = embeddings[0].unsqueeze(0)
    candidate_emb = embeddings[1].unsqueeze(0)
    
    similarity = F.cosine_similarity(query_emb, candidate_emb, dim=1)
    similarity_score = similarity.item()
    
    return (similarity_score + 1.0) / 2.0


def compute_ensemble_score(query_image_path, candidate_image_path, faiss_score=None):
    """
    Compute ensemble score combining multiple similarity metrics.
    
    Weights:
    - Multi-crop CLIP: 50% (primary semantic similarity)
    - Histogram: 15% (color distribution)
    - Structural: 15% (edge/layout similarity)  
    - FAISS score: 20% (initial retrieval confidence)
    
    Returns:
        dict: Contains all individual scores and final ensemble score
    """
    # Compute individual scores
    clip_score = compute_multi_crop_clip_score(query_image_path, candidate_image_path)
    hist_score = compute_histogram_similarity(query_image_path, candidate_image_path)
    struct_score = compute_structural_similarity(query_image_path, candidate_image_path)
    
    # Normalize FAISS score if provided
    if faiss_score is not None:
        # FAISS inner product scores are typically 0-1 for normalized vectors
        normalized_faiss = min(max(faiss_score, 0.0), 1.0)
    else:
        normalized_faiss = clip_score  # Use CLIP as fallback
    
    # Ensemble with weights
    ensemble = (
        0.50 * clip_score +      # Semantic similarity (most important)
        0.15 * hist_score +      # Color distribution
        0.15 * struct_score +    # Structural layout
        0.20 * normalized_faiss  # Initial retrieval confidence
    )
    
    return {
        'clip_score': clip_score,
        'histogram_score': hist_score,
        'structural_score': struct_score,
        'faiss_score': normalized_faiss,
        'ensemble_score': ensemble
    }


def rerank_with_clip(query_image_path, candidate_results, top_k=10):
    """
    Production-grade reranking using ensemble scoring.
    
    Uses multiple similarity metrics to ensure the most similar
    images appear in the top 1-3 positions.
    
    Args:
        query_image_path: Path to query image
        candidate_results: List of initial search results from FAISS
        top_k: Number of top results to return
        
    Returns:
        list: Reranked results with ensemble scores
    """
    if not candidate_results:
        return []
    
    print(f"[Reranker] 🔄 Enhanced reranking {len(candidate_results)} candidates...")
    print(f"[Reranker] Using ensemble scoring (CLIP + Histogram + Structural + FAISS)")
    
    for idx, result in enumerate(candidate_results):
        component_name = result['name']
        component_path = os.path.join(DATA_DIR, component_name)
        
        if not os.path.exists(component_path):
            print(f"[Reranker] ⚠️  {component_name} not found, skipping")
            result['ensemble_score'] = 0.0
            result['deep_score'] = 0.0
            continue
        
        try:
            # Get original FAISS score
            original_faiss_score = result.get('score', result.get('base_score', 0.5))
            
            # Compute ensemble score
            scores = compute_ensemble_score(
                query_image_path, 
                component_path,
                faiss_score=original_faiss_score
            )
            
            # Store all scores for transparency
            result['clip_score'] = scores['clip_score']
            result['histogram_score'] = scores['histogram_score']
            result['structural_score'] = scores['structural_score']
            result['faiss_score_original'] = original_faiss_score
            result['ensemble_score'] = scores['ensemble_score']
            result['deep_score'] = scores['ensemble_score']  # For compatibility
            result['score'] = scores['ensemble_score']  # Primary score for ranking
            
        except Exception as e:
            print(f"[Reranker] Error processing {component_name}: {e}")
            result['ensemble_score'] = result.get('score', 0.0)
            result['deep_score'] = result.get('score', 0.0)
        
        # Progress indicator
        if (idx + 1) % 5 == 0:
            print(f"[Reranker]   Processed {idx + 1}/{len(candidate_results)}...")
    
    # Sort by ensemble score (descending)
    candidate_results.sort(key=lambda x: x.get('ensemble_score', 0.0), reverse=True)
    
    # Take top_k
    reranked_results = candidate_results[:top_k]
    
    # Update ranks
    for i, result in enumerate(reranked_results):
        result['rank'] = i + 1
    
    if reranked_results:
        top = reranked_results[0]
        print(f"[Reranker] ✅ Complete! Top result: {top['name']}")
        print(f"[Reranker]    Ensemble: {top.get('ensemble_score', 0):.4f}")
        print(f"[Reranker]    CLIP: {top.get('clip_score', 0):.4f}, Hist: {top.get('histogram_score', 0):.4f}, Struct: {top.get('structural_score', 0):.4f}")
    
    return reranked_results


# Keep the old function for backward compatibility
def compute_deep_clip_score(query_image_path, candidate_image_path):
    """Legacy function - now uses multi-crop scoring."""
    return compute_multi_crop_clip_score(query_image_path, candidate_image_path)
