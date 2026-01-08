# app/services/reranker_service.py
"""
Reranker Service Module.
Handles CLIP-based reranking for improved search accuracy.
"""
import os
import torch.nn.functional as F
from models.clip_model import load_model, get_device
from utils.image_preprocessing import preprocess_image_with_padding
from config import DATA_DIR, IMG_SIZE


def compute_deep_clip_score(query_image_path, candidate_image_path):
    """
    IMPROVEMENT 3: Deep CLIP Scoring for Reranking
    Compute deep similarity score between two images using CLIP.
    This is more accurate than cosine similarity of cached embeddings
    because it processes both images together with fresh encoding.
    
    Args:
        query_image_path (str): Path to query image
        candidate_image_path (str): Path to candidate image
    
    Returns:
        float: Similarity score (0.0 to 1.0, higher is better)
    """
    m = load_model()
    device = get_device()
    
    # Load and preprocess both images
    query_img = preprocess_image_with_padding(query_image_path, IMG_SIZE)
    candidate_img = preprocess_image_with_padding(candidate_image_path, IMG_SIZE)
    
    # Encode both images
    embeddings = m.encode([query_img, candidate_img], convert_to_tensor=True, device=device)
    
    # Compute cosine similarity using PyTorch
    # embeddings shape: [2, 512] - two images with 512-dim embeddings
    query_emb = embeddings[0].unsqueeze(0)      # Shape: [1, 512]
    candidate_emb = embeddings[1].unsqueeze(0)  # Shape: [1, 512]
    
    # Compute cosine similarity (dim=1 to compute across feature dimension)
    similarity = F.cosine_similarity(query_emb, candidate_emb, dim=1)
    
    # Convert to scalar (similarity is a 1-element tensor)
    similarity_score = similarity.item()
    
    # Normalize to 0-1 range (cosine similarity is -1 to 1)
    normalized_score = (similarity_score + 1.0) / 2.0
    
    return normalized_score


def rerank_with_clip(query_image_path, candidate_results, top_k=10):
    """
    IMPROVEMENT 3: CLIP-based Reranking
    Rerank candidate results using deep CLIP scoring for improved accuracy.
    
    This performs a second-stage ranking where we compute fresh CLIP embeddings
    for both the query and each candidate, providing more accurate similarity
    scores than the initial FAISS retrieval.
    
    Args:
        query_image_path (str): Path to query image
        candidate_results (list): List of initial search results from FAISS
        top_k (int): Number of top results to return after reranking
    
    Returns:
        list: Reranked list of results (limited to top_k)
    """
    if not candidate_results:
        return []
    
    print(f"[Reranker] 🔄 Reranking {len(candidate_results)} candidates with deep CLIP scoring...")
    
    for idx, result in enumerate(candidate_results):
        component_name = result['name']
        component_path = os.path.join(DATA_DIR, component_name)
        
        # Check if file exists
        if not os.path.exists(component_path):
            print(f"[Reranker] ⚠️  Warning: {component_name} not found, skipping")
            result['deep_score'] = 0.0
            continue
        
        # Compute deep similarity score
        deep_score = compute_deep_clip_score(query_image_path, component_path)
        
        # Store both original and deep scores for comparison
        result['faiss_score'] = result['score']  # Original FAISS score
        result['deep_score'] = deep_score
        result['score'] = deep_score  # Use deep score as primary score
        
        # Progress indicator for large batches
        if (idx + 1) % 10 == 0:
            print(f"[Reranker]   Processed {idx + 1}/{len(candidate_results)} candidates...")
    
    # Sort by deep score (descending)
    candidate_results.sort(key=lambda x: x.get('deep_score', 0.0), reverse=True)
    
    # Take top_k after reranking
    reranked_results = candidate_results[:top_k]
    
    # Update ranks
    for i, result in enumerate(reranked_results):
        result['rank'] = i + 1
    
    if reranked_results:
        print(f"[Reranker] ✅ Reranking complete. Top score: {reranked_results[0]['deep_score']:.4f}")
    else:
        print(f"[Reranker] ⚠️  No results after reranking")
    
    return reranked_results
