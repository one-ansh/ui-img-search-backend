# app/routes/ultra_search.py
"""
Ultra Search Routes.
Handles ultra-accurate component search using multi-stage ensemble.
"""
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os

from config import UPLOAD_DIR, AI_FINDER_PASSWORD
from utils.image_preprocessing import allowed_file
from services.ensemble_service import ensemble_search

ultra_search_bp = Blueprint('ultra_search', __name__)


@ultra_search_bp.route('/comp-sherlock-api/ultra-search', methods=['POST'])
def ultra_search():
    """
    Ultra-accurate component search using multi-stage ensemble.
    
    Headers:
        X-AI-Password: Password for authentication
        
    Form data:
        image: Image file to search for
        top_k: Number of results (default: 5)
        
    Returns:
        JSON response with matched components and detailed scores
    """
    # Password authentication
    password = request.headers.get('X-AI-Password', '')
    if password != AI_FINDER_PASSWORD:
        return jsonify({
            "success": False,
            "error": "Invalid password"
        }), 401
    
    # Validate image
    if 'image' not in request.files:
        return jsonify({
            "success": False,
            "error": "No image file provided"
        }), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({
            "success": False,
            "error": "No selected file"
        }), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Invalid file type. Supported: PNG, JPG, JPEG, WEBP"
        }), 400
    
    try:
        # Get top_k parameter
        top_k = request.form.get('top_k', 5, type=int)
        top_k = max(1, min(10, top_k))  # Clamp between 1-10
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_DIR, f"ultra_temp_{filename}")
        file.save(temp_path)
        
        # Perform ensemble search
        results = ensemble_search(temp_path, top_k=top_k)
        
        # Clean up temp file
        os.remove(temp_path)
        
        if not results:
            return jsonify({
                "success": True,
                "query_image": filename,
                "message": "No matching components found",
                "results": []
            })
        
        # Build response with image URLs
        for result in results:
            result['image_url'] = f"/comp-sherlock-api/component-image/{result['filename']}"
        
        # Determine if match is confident
        best_match = results[0]
        is_confident = best_match['confidence'] in ['VERY_HIGH', 'HIGH']
        
        return jsonify({
            "success": True,
            "query_image": filename,
            "best_match": {
                "name": best_match['filename'],
                "confidence": best_match['confidence'],
                "ensemble_score": best_match['ensemble_score'],
                "image_url": best_match['image_url']
            },
            "is_confident_match": is_confident,
            "all_results": results,
            "method": "ensemble",
            "stages": ["CLIP", "pHash", "SSIM", "Histogram", "ORB"]
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@ultra_search_bp.route('/comp-sherlock-api/ultra-status', methods=['GET'])
def ultra_status():
    """
    Check ultra search service status.
    
    Returns:
        JSON with service status
    """
    from services.index_service import get_index
    from services.metadata_service import get_metadata
    
    index = get_index()
    metadata = get_metadata()
    
    return jsonify({
        "success": True,
        "method": "ensemble",
        "stages": ["CLIP", "pHash", "SSIM", "Histogram", "ORB"],
        "index_loaded": index is not None,
        "components_count": len(metadata) if metadata else 0,
        "ready": index is not None and len(metadata) > 0
    })
