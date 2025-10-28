# app/app.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
import numpy as np
import faiss
from PIL import Image
from sentence_transformers import SentenceTransformer
import torch
from werkzeug.utils import secure_filename
import subprocess
import json
from datetime import datetime
from threading import Thread, Lock

app = Flask(__name__)
CORS(app)

# CONFIG
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../data/existing_components")
UPLOAD_DIR = os.path.join(BASE_DIR, "../data/uploads")
EMB_FILE = os.path.join(BASE_DIR, "../data/image_embeddings.npy")
NAMES_FILE = os.path.join(BASE_DIR, "../data/image_names.npy")
METADATA_FILE = os.path.join(BASE_DIR, "../data/component_metadata.json")
MODEL_NAME = "clip-ViT-B-32"
IMG_SIZE = 224
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# Security: Load deletion password from environment variable
# Create .env file with: DELETION_PASSWORD=your_secure_password
DELETION_PASSWORD = os.getenv("DELETION_PASSWORD", "ansh123")  # Default for dev only
if DELETION_PASSWORD == "ansh123":
    print("⚠️  WARNING: Using default deletion password. Set DELETION_PASSWORD in .env for production!")

# Ensure upload directory exists
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Global variables for model and index
model = None
index = None
embeddings = None
names = None
metadata = {}
index_lock = Lock()  # Thread-safe lock for FAISS index updates

device = "cuda" if torch.cuda.is_available() else "cpu"

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    global model
    if model is None:
        try:
            print("Loading SentenceTransformer model...")
            model = SentenceTransformer(MODEL_NAME)
            model.to(device)
            print(f"✅ Model loaded on {device}")
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            print("💡 Solution: Run with internet connection ONCE to download model")
            print(f"   Model will be cached at: ~/.cache/huggingface/")
            print(f"   Run: python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{MODEL_NAME}')\"")
            raise SystemExit("Model loading failed - see above for fix")
    return model

def load_index():
    global index, embeddings, names
    try:
        embeddings = np.load(EMB_FILE)
        names = np.load(NAMES_FILE)
        embeddings = np.ascontiguousarray(embeddings.astype("float32"))
        
        d = embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)
        print(f"FAISS index loaded with {index.ntotal} vectors")
        return True
    except Exception as e:
        print(f"Error loading index: {e}")
        return False

def load_metadata():
    global metadata
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    return metadata

def save_metadata():
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)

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
    
    # IMPROVEMENT 1: Use smart padding color (average of edge pixels)
    # Instead of white, use the dominant edge color to blend naturally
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

def embed_image(image_path):
    # Use smart padding instead of distorting resize
    img = preprocess_image_with_padding(image_path, IMG_SIZE)
    m = load_model()
    q = m.encode([img], convert_to_tensor=False, device=device)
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
        image_path: Path to image file
        text_description: Optional text description (e.g., "loan summary calculator")
        text_weight: How much to weight text vs image (0.0 = only image, 1.0 = only text)
    
    Returns:
        Combined normalized embedding
    """
    m = load_model()
    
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

def rebuild_embeddings():
    """Run embed_images.py to rebuild the embeddings"""
    try:
        script_path = os.path.join(BASE_DIR, "embed_images.py")
        
        # Use sys.executable to ensure we use the same Python interpreter
        # that's running this Flask app (which should have all dependencies)
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        print("Rebuild embeddings output:", result.stdout)
        if result.stderr:
            print("Rebuild embeddings stderr:", result.stderr)
            
        if result.returncode == 0:
            # Reload the index after rebuilding
            load_index()
            return True, "Embeddings rebuilt successfully"
        else:
            error_msg = f"Returncode: {result.returncode}, stderr: {result.stderr}"
            print(f"Rebuild failed: {error_msg}")
            return False, error_msg
    except subprocess.TimeoutExpired:
        return False, "Embedding rebuild timed out (>5 minutes)"
    except Exception as e:
        print(f"Rebuild exception: {str(e)}")
        return False, str(e)

def add_single_embedding(image_path, image_name):
    """
    Incrementally add a single image embedding without rebuilding all.
    This is much faster than rebuilding the entire index.
    """
    global index, embeddings, names
    
    try:
        print(f"[Incremental] Adding embedding for: {image_name}")
        
        # 1. Embed only the new image (fast - ~0.2s)
        new_embedding = embed_image(image_path)
        
        with index_lock:  # Thread-safe
            # 2. Load existing embeddings
            existing_embs = np.load(EMB_FILE)
            existing_names = np.load(NAMES_FILE)
            
            # 3. Check if already exists (avoid duplicates)
            if image_name in existing_names:
                print(f"[Incremental] {image_name} already exists, skipping")
                return True, "Already exists"
            
            # 4. Append new embedding
            updated_embs = np.vstack([existing_embs, new_embedding])
            updated_names = np.append(existing_names, image_name)
            
            # 5. Save updated arrays
            np.save(EMB_FILE, updated_embs)
            np.save(NAMES_FILE, updated_names)
            
            # 6. Rebuild FAISS index with updated embeddings
            embeddings = updated_embs
            names = updated_names
            d = embeddings.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(embeddings)
            
            print(f"[Incremental] Successfully added {image_name}. Total: {index.ntotal}")
            return True, f"Added {image_name} successfully"
            
    except Exception as e:
        error_msg = f"Incremental embedding failed: {str(e)}"
        print(f"[Incremental] Error: {error_msg}")
        return False, error_msg

def add_single_embedding_async(image_path, image_name):
    """
    Async wrapper for add_single_embedding.
    Runs in background thread without blocking the response.
    """
    try:
        success, message = add_single_embedding(image_path, image_name)
        if success:
            print(f"[Async] Background embedding completed: {message}")
        else:
            print(f"[Async] Background embedding failed: {message}")
    except Exception as e:
        print(f"[Async] Exception in background thread: {str(e)}")

def remove_single_embedding(image_name):
    """
    Incrementally remove a single image embedding without rebuilding all.
    This is much faster than rebuilding the entire index.
    """
    global index, embeddings, names
    
    try:
        print(f"[Incremental Delete] Removing embedding for: {image_name}")
        
        with index_lock:  # Thread-safe
            # 1. Load existing embeddings
            existing_embs = np.load(EMB_FILE)
            existing_names = np.load(NAMES_FILE)
            
            # 2. Find the index of the image to remove
            if image_name not in existing_names:
                print(f"[Incremental Delete] {image_name} not found in embeddings")
                return True, "Not found in embeddings"
            
            # 3. Get the index and remove it
            idx_to_remove = np.where(existing_names == image_name)[0][0]
            updated_embs = np.delete(existing_embs, idx_to_remove, axis=0)
            updated_names = np.delete(existing_names, idx_to_remove)
            
            # 4. Save updated arrays
            np.save(EMB_FILE, updated_embs)
            np.save(NAMES_FILE, updated_names)
            
            # 5. Rebuild FAISS index with updated embeddings
            embeddings = updated_embs
            names = updated_names
            d = embeddings.shape[1]
            index = faiss.IndexFlatIP(d)
            index.add(embeddings)
            
            print(f"[Incremental Delete] Successfully removed {image_name}. Total: {index.ntotal}")
            return True, f"Removed {image_name} successfully"
            
    except Exception as e:
        error_msg = f"Incremental deletion failed: {str(e)}"
        print(f"[Incremental Delete] Error: {error_msg}")
        return False, error_msg

def remove_single_embedding_async(image_name):
    """
    Async wrapper for remove_single_embedding.
    Runs in background thread without blocking the response.
    """
    try:
        success, message = remove_single_embedding(image_name)
        if success:
            print(f"[Async Delete] Background removal completed: {message}")
        else:
            print(f"[Async Delete] Background removal failed: {message}")
    except Exception as e:
        print(f"[Async Delete] Exception in background thread: {str(e)}")

# Initialize on startup
load_model()
load_index()
load_metadata()

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "device": device,
        "total_components": index.ntotal if index else 0
    })

@app.route('/api/search-similar', methods=['POST'])
def search_similar():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400
    
    try:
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
                "image_url": f"/api/component-image/{component_name}",
                "metadata": component_meta
            })
        
        # Re-sort by final boosted score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        # Take top_k after re-ranking
        results = results[:top_k]
        
        # Update ranks after re-sorting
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

@app.route('/api/add-component', methods=['POST'])
def add_component():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400
    
    try:
        # Get component metadata
        component_name = request.form.get('name', file.filename)
        component_type = request.form.get('type', 'Unknown')
        description = request.form.get('description', '')
        
        # Get original file extension
        original_filename = secure_filename(file.filename)
        file_extension = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else 'png'
        
        # Create new filename from component name + extension
        # Replace spaces and special chars with underscores
        safe_component_name = component_name.strip().replace(' ', '_')
        safe_component_name = secure_filename(safe_component_name)
        new_filename = f"{safe_component_name}.{file_extension}"
        
        # Ensure unique filename (append number if exists)
        base_name = safe_component_name
        counter = 1
        while os.path.exists(os.path.join(DATA_DIR, new_filename)):
            new_filename = f"{base_name}_{counter}.{file_extension}"
            counter += 1
        
        # Save to existing_components directory with new filename
        component_path = os.path.join(DATA_DIR, new_filename)
        file.save(component_path)
        
        # Save metadata with new filename
        metadata[new_filename] = {
            "name": component_name,
            "type": component_type,
            "description": description,
            "added_date": datetime.now().isoformat(),
            "filename": new_filename
        }
        save_metadata()
        
        # 🚀 NEW: Incremental + Async embedding (instant response!)
        # Start background thread to add embedding incrementally
        thread = Thread(
            target=add_single_embedding_async, 
            args=(component_path, new_filename),
            daemon=True
        )
        thread.start()
        
        # Return immediately without waiting for embedding
        return jsonify({
            "success": True,
            "message": "Component added successfully! Embedding updating in background...",
            "component": metadata[new_filename],
            "note": "Component is searchable within seconds"
        })
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/component-info', methods=['POST'])
def component_info():
    """Get component information by name or image"""
    try:
        # Check if image is provided
        if 'image' in request.files:
            file = request.files['image']
            if file and allowed_file(file.filename):
                # Save temp and find most similar
                filename = secure_filename(file.filename)
                temp_path = os.path.join(UPLOAD_DIR, f"temp_{filename}")
                file.save(temp_path)
                
                # Find most similar component
                q = embed_image(temp_path)
                distances, indices = index.search(q, 1)
                component_name = str(names[indices[0][0]])
                
                os.remove(temp_path)
            else:
                return jsonify({"error": "Invalid image file"}), 400
        else:
            # Get by name
            component_name = request.form.get('name', '')
            if not component_name:
                return jsonify({"error": "No name or image provided"}), 400
        
        # Get metadata
        component_meta = metadata.get(component_name, {
            "name": component_name,
            "type": "Unknown",
            "description": "No description available",
            "filename": component_name
        })
        
        return jsonify({
            "success": True,
            "component": component_meta,
            "image_url": f"/api/component-image/{component_name}"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/components', methods=['GET'])
def get_all_components():
    """Get list of all components"""
    try:
        components = []
        for i, name in enumerate(names):
            component_name = str(name)
            component_meta = metadata.get(component_name, {
                "name": component_name,
                "type": "Unknown",
                "description": "",
                "filename": component_name
            })
            components.append({
                "id": i,
                "name": component_name,
                "image_url": f"/api/component-image/{component_name}",
                "metadata": component_meta
            })
        
        return jsonify({
            "success": True,
            "total": len(components),
            "components": components
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/component-image/<filename>')
def get_component_image(filename):
    """Serve component images"""
    try:
        return send_from_directory(DATA_DIR, filename)
    except Exception as e:
        return jsonify({"error": "Image not found"}), 404

@app.route('/api/classify-brd', methods=['POST'])
def classify_brd():
    """Classify BRD text to determine if it's Static or Solid component"""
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

@app.route('/api/delete-component', methods=['DELETE'])
def delete_component():
    """Delete a component (password protected) with async embedding removal"""
    try:
        data = request.get_json()
        filename = data.get('filename')
        password = data.get('password')
        
        if not password:
            return jsonify({"success": False, "error": "Password required"}), 400
            
        if password != DELETION_PASSWORD:
            return jsonify({"success": False, "error": "Incorrect password"}), 401
            
        if not filename:
            return jsonify({"success": False, "error": "Filename required"}), 400
        
        # Find and delete the image file
        component_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(component_path):
            return jsonify({"success": False, "error": "Component not found"}), 404
        
        # Delete the file
        os.remove(component_path)
        
        # Remove from metadata
        load_metadata()
        if filename in metadata:
            del metadata[filename]
            save_metadata()
        
        # 🚀 NEW: Incremental + Async embedding removal (instant response!)
        # Start background thread to remove embedding incrementally
        thread = Thread(
            target=remove_single_embedding_async,
            args=(filename,),
            daemon=True
        )
        thread.start()
        
        # Return immediately without waiting for embedding removal
        return jsonify({
            "success": True,
            "message": f"Component '{filename}' deleted successfully! Embedding updating in background...",
            "note": "Component removed from search within seconds"
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/update-component', methods=['PUT'])
def update_component():
    """Update component metadata and optionally rename file"""
    try:
        data = request.get_json()
        old_filename = data.get('old_filename')
        new_name = data.get('name', '').strip()
        new_type = data.get('type', '')
        new_description = data.get('description', '')
        
        if not old_filename:
            return jsonify({"success": False, "error": "Original filename required"}), 400
        
        if not new_name:
            return jsonify({"success": False, "error": "Component name is required"}), 400
        
        # Check if old file exists
        old_path = os.path.join(DATA_DIR, old_filename)
        if not os.path.exists(old_path):
            return jsonify({"success": False, "error": "Component not found"}), 404
        
        # Load current metadata
        load_metadata()
        
        # Get file extension from old filename
        file_extension = old_filename.rsplit('.', 1)[1].lower() if '.' in old_filename else 'png'
        
        # Create new filename from component name
        safe_component_name = new_name.replace(' ', '_')
        safe_component_name = secure_filename(safe_component_name)
        new_filename = f"{safe_component_name}.{file_extension}"
        
        # If filename changed, rename the file
        if new_filename != old_filename:
            # Ensure unique filename (append number if exists)
            base_name = safe_component_name
            counter = 1
            while os.path.exists(os.path.join(DATA_DIR, new_filename)) and new_filename != old_filename:
                new_filename = f"{base_name}_{counter}.{file_extension}"
                counter += 1
            
            # Rename the file
            new_path = os.path.join(DATA_DIR, new_filename)
            os.rename(old_path, new_path)
            
            # Update metadata with new filename as key
            if old_filename in metadata:
                del metadata[old_filename]
        else:
            new_filename = old_filename
        
        # Update metadata
        metadata[new_filename] = {
            "name": new_name,
            "type": new_type,
            "description": new_description,
            "filename": new_filename
        }
        
        save_metadata()
        
        # If filename changed, rebuild embeddings to update names array
        if new_filename != old_filename:
            rebuild_embeddings()
        
        return jsonify({
            "success": True,
            "message": "Component updated successfully",
            "component": metadata[new_filename]
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
