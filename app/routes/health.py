# app/routes/health.py
"""
Health Check Route.
Simple endpoint to check if the service is running.
"""
from flask import Blueprint, jsonify
from models.clip_model import get_device
from services.index_service import get_index

health_bp = Blueprint('health', __name__)


@health_bp.route('/comp-sherlock-api/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    
    Returns:
        JSON response with service status
    """
    index = get_index()
    return jsonify({
        "status": "healthy",
        "device": get_device(),
        "total_components": index.ntotal if index else 0
    })
