# app/app.py
"""
UI Image Search Backend - Main Application
A Flask application for semantic image search using CLIP embeddings.

This modular application provides:
- CLIP-based image similarity search
- Component management (CRUD operations)
- FAISS index for fast similarity search
- CLIP-based reranking for improved accuracy
"""
# Load environment variables FIRST before any other imports
import os
from dotenv import load_dotenv

# Calculate absolute path to .env file
_current_dir = os.path.dirname(os.path.abspath(__file__))
_env_path = os.path.join(_current_dir, "..", ".env")
load_dotenv(dotenv_path=_env_path)
print(f"[App] Loaded .env from: {_env_path}")

from flask import Flask
from flask_cors import CORS
import os

# Import configuration
from config import UPLOAD_DIR, DATA_DIR

# Import services for initialization
from models.clip_model import load_model
from services.index_service import load_index
from services.metadata_service import load_metadata

# Import route blueprints
from routes.health import health_bp
from routes.search import search_bp
from routes.components import components_bp
from routes.ai_search import ai_search_bp
from routes.ultra_search import ultra_search_bp

# Create Flask application
app = Flask(__name__)

CORS(app, origins=[
    "http://localhost:3000",  # React dev server
    "http://localhost:5000",  # Flask server (for same-origin requests)
    # Add your production domain(s) here:
    # "https://app.yourdomain.com",
])

# Ensure required directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Initialize services on startup
print("=" * 60)
print("Initializing UI Image Search Backend...")
print("=" * 60)

print("\n[1/3] Loading CLIP model...")
load_model()

print("\n[2/3] Loading FAISS index...")
load_index()

print("\n[3/3] Loading component metadata...")
load_metadata()

print("\n" + "=" * 60)
print("✅ Initialization complete!")
print("=" * 60)

# Register route blueprints
app.register_blueprint(health_bp)
app.register_blueprint(search_bp)
app.register_blueprint(components_bp)
app.register_blueprint(ai_search_bp)
app.register_blueprint(ultra_search_bp)

print("\n📋 Registered routes:")
print("  - Health:      /comp-sherlock-api/health")
print("  - Search:      /comp-sherlock-api/search-similar")
print("  - Search:      /comp-sherlock-api/classify-brd")
print("  - AI Search:   /comp-sherlock-api/ai-search-similar")
print("  - AI Search:   /comp-sherlock-api/ai-status")
print("  - Ultra:       /comp-sherlock-api/ultra-search")
print("  - Ultra:       /comp-sherlock-api/ultra-status")
print("  - Components:  /comp-sherlock-api/components")
print("  - Components:  /comp-sherlock-api/component-image/<filename>")
print("  - Components:  /comp-sherlock-api/add-component")
print("  - Components:  /comp-sherlock-api/component-info")
print("  - Components:  /comp-sherlock-api/update-component")
print("  - Components:  /comp-sherlock-api/delete-component")

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 Starting Flask development server...")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
