# app/routes/search.py
"""
Search Routes.
Handles search-related endpoints including similarity search and BRD classification.
"""
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os
from utils.image_preprocessing import allowed_file
from services.embedding_service import embed_image, embed_image_with_text
from services.reranker_service import rerank_with_clip
from services.index_service import get_index, get_names
from services.metadata_service import get_metadata
from config import UPLOAD_DIR

search_bp = Blueprint('search', __name__)


@search_bp.route('/comp-sherlock-api/search-similar', methods=['POST'])
def search_similar():
    """
    Search for similar components using image similarity.
    Supports optional text-enhanced search and CLIP-based reranking.
    
    Form data:
        image: Image file to search for
        top_k: Number of results to return (default: 10)
        query_text: Optional text description for multimodal search
        
    Returns:
        JSON response with ranked similar components
    """
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400
    
    try:
        # Get index and names
        index = get_index()
        names = get_names()
        metadata = get_metadata()
        
        # Check if index has any components
        if index is None or len(names) == 0:
            return jsonify({
                "success": False,
                "error": "No components in database yet. Add components first.",
                "results": []
            }), 404
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_DIR, f"temp_{filename}")
        file.save(temp_path)
        
        # Get top_k from request, default to 10
        top_k = int(request.form.get('top_k', 10))
        
        # IMPROVEMENT 3: Use multimodal search if query text provided
        query_text = request.form.get('query_text', '')
        
        if query_text and query_text.strip():
            # Use text-enhanced search
            q = embed_image_with_text(temp_path, query_text, text_weight=0.2)
        else:
            # Pure image search
            q = embed_image(temp_path)
        
        # Search with higher k to allow re-ranking
        search_k = min(top_k * 3, len(names))  # Get 3x more for re-ranking
        distances, indices = index.search(q, search_k)
        
        # IMPROVEMENT 3: Intelligent re-ranking with metadata boost
        results = []
        for rank, idx in enumerate(indices[0]):
            component_name = str(names[idx])
            base_score = float(distances[0][rank])
            
            # Get metadata if available
            component_meta = metadata.get(component_name, {})
            
            # Calculate boosted score based on metadata similarity
            boost = 0.0
            
            # Boost if query filename matches component name/type
            if query_text:
                query_lower = query_text.lower()
                name_lower = component_meta.get('name', '').lower()
                type_lower = component_meta.get('type', '').lower()
                desc_lower = component_meta.get('description', '').lower()
                
                # Keyword matching boost
                if any(word in name_lower for word in query_lower.split()):
                    boost += 0.05
                if any(word in type_lower for word in query_lower.split()):
                    boost += 0.03
                if any(word in desc_lower for word in query_lower.split()):
                    boost += 0.02
            
            # Also boost based on filename similarity to query filename
            query_name_parts = filename.lower().replace('_', ' ').replace('.png', '').split()
            component_name_parts = component_name.lower().replace('_', ' ').replace('.png', '').split()
            
            # Calculate word overlap
            common_words = set(query_name_parts) & set(component_name_parts)
            if common_words:
                overlap_ratio = len(common_words) / max(len(query_name_parts), len(component_name_parts))
                boost += overlap_ratio * 0.08  # Up to 8% boost for full name match
            
            # Apply boost (clamp to reasonable range)
            final_score = min(base_score + boost, 1.0)
            
            results.append({
                "rank": rank + 1,
                "name": component_name,
                "score": final_score,
                "base_score": base_score,
                "boost": boost,
                "image_url": f"/comp-sherlock-api/component-image/{component_name}",
                "metadata": component_meta
            })
        
        # Re-sort by final boosted score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        # IMPROVEMENT 4: Apply CLIP-based reranking to top candidates
        # Instead of just taking top_k, rerank with deep CLIP scoring for better accuracy
        if len(results) > 0:
            # Take top 3x candidates for reranking (more candidates = better chance of finding best match)
            # But limit to reasonable number to avoid slowdown
            num_candidates_to_rerank = min(len(results), max(top_k * 3, 30))
            candidates_for_reranking = results[:num_candidates_to_rerank]
            
            print(f"[Search] Applying CLIP reranker to top {num_candidates_to_rerank} candidates...")
            
            # Rerank using deep CLIP scoring
            results = rerank_with_clip(temp_path, candidates_for_reranking, top_k)
        else:
            # No results, just limit to top_k
            results = results[:top_k]
            
            # Update ranks after limiting
            for i, result in enumerate(results):
                result['rank'] = i + 1
        
        # Clean up temp file
        os.remove(temp_path)
        
        return jsonify({
            "success": True,
            "results": results,
            "query_image": filename
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@search_bp.route('/comp-sherlock-api/classify-brd', methods=['POST'])
def classify_brd():
    """
    Classify BRD text to determine if it's Static or Solid component.
    
    JSON body:
        text: BRD text to classify
        
    Returns:
        JSON response with classification result
    """
    try:
        data = request.get_json()
        brd_text = data.get('text', '')
        
        if not brd_text:
            return jsonify({"error": "No BRD text provided"}), 400
        
        # Simple classification logic (you can enhance this with actual AI model)
        brd_lower = brd_text.lower()
        
        # Keywords for Static components
        static_keywords = ['static', 'fixed', 'constant', 'unchanging', 'display only', 'read-only']
        # Keywords for Solid/Interactive components
        solid_keywords = ['interactive', 'clickable', 'button', 'input', 'form', 'dynamic', 'action']
        
        static_score = sum(1 for kw in static_keywords if kw in brd_lower)
        solid_score = sum(1 for kw in solid_keywords if kw in brd_lower)
        
        if solid_score > static_score:
            classification = "Solid Component"
            confidence = min(0.95, 0.6 + (solid_score * 0.1))
        elif static_score > solid_score:
            classification = "Static Component"
            confidence = min(0.95, 0.6 + (static_score * 0.1))
        else:
            classification = "Uncertain"
            confidence = 0.5
        
        return jsonify({
            "success": True,
            "classification": classification,
            "confidence": confidence,
            "analysis": {
                "static_indicators": static_score,
                "solid_indicators": solid_score,
                "text_length": len(brd_text)
            }
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500
