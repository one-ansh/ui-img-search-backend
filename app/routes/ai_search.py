# app/routes/ai_search.py
"""
AI Search Routes.
Handles AI-powered component search using LLM vision models.
"""
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os

from config import UPLOAD_DIR, AI_FINDER_PASSWORD
from utils.image_preprocessing import allowed_file
from services.llm_service import analyze_image_with_llm, get_available_providers
from services.catalog_service import get_component_catalog, find_component_file

ai_search_bp = Blueprint('ai_search', __name__)


@ai_search_bp.route('/comp-sherlock-api/ai-search-similar', methods=['POST'])
def ai_search_similar():
    """
    AI-powered component search using LLM vision models.
    
    Headers:
        X-AI-Password: Password for authentication
        
    Form data:
        image: Image file to search for
        
    Returns:
        JSON response with matched component and explanation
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
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = os.path.join(UPLOAD_DIR, f"ai_temp_{filename}")
        file.save(temp_path)
        
        # Get component catalog
        catalog = get_component_catalog()
        
        if not catalog:
            os.remove(temp_path)
            return jsonify({
                "success": False,
                "error": "No components in database. Add components first."
            }), 404
        
        # Analyze with LLM
        result = analyze_image_with_llm(temp_path, catalog)
        
        # Clean up temp file
        os.remove(temp_path)
        
        # Handle errors
        if result.get("error"):
            return jsonify({
                "success": False,
                "error": result["error"],
                "available_providers": get_available_providers()
            }), 500
        
        # Build response
        response = {
            "success": True,
            "query_image": filename,
            "provider": result["provider"]
        }
        
        if result["match"]:
            # Find actual file for the match
            component_file = find_component_file(result["match"])
            
            response["result"] = {
                "name": result["match"],
                "filename": component_file,
                "confidence": result["confidence"],
                "reasoning": result["reasoning"],
                "image_url": f"/comp-sherlock-api/component-image/{component_file}" if component_file else None
            }
        else:
            response["result"] = None
            response["message"] = "No matching component found"
            response["reasoning"] = result.get("reasoning", "The uploaded image does not match any existing component.")
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@ai_search_bp.route('/comp-sherlock-api/ai-status', methods=['GET'])
def ai_status():
    """
    Check AI service status and available providers.
    
    Returns:
        JSON with available providers and catalog size
    """
    catalog = get_component_catalog()
    providers = get_available_providers()
    
    return jsonify({
        "success": True,
        "available_providers": providers,
        "catalog_size": len(catalog),
        "ready": len(providers) > 0 and len(catalog) > 0
    })
