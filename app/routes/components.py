# app/routes/components.py
"""
Component Routes.
Handles all component CRUD operations (Create, Read, Update, Delete).
"""
from flask import Blueprint, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from datetime import datetime
from threading import Thread
import os
from utils.image_preprocessing import allowed_file
from services.embedding_service import embed_image
from services.index_service import (
    get_index, get_names, 
    add_single_embedding_async, 
    remove_single_embedding_async,
    rebuild_embeddings
)
from services.metadata_service import get_metadata, save_metadata, load_metadata
from config import DATA_DIR, UPLOAD_DIR, DELETION_PASSWORD

components_bp = Blueprint('components', __name__)


@components_bp.route('/comp-sherlock-api/add-component', methods=['POST'])
def add_component():
    """
    Add a new component to the database.
    
    Form data:
        image: Component image file
        name: Component name
        type: Component type
        description: Component description
        
    Returns:
        JSON response with success status and component details
    """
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
        metadata = get_metadata()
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


@components_bp.route('/comp-sherlock-api/component-info', methods=['POST'])
def component_info():
    """
    Get component information by name or image.
    
    Form data (either):
        name: Component name
        OR
        image: Component image file
        
    Returns:
        JSON response with component metadata
    """
    try:
        index = get_index()
        names = get_names()
        metadata = get_metadata()
        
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
            "image_url": f"/comp-sherlock-api/component-image/{component_name}"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@components_bp.route('/comp-sherlock-api/components', methods=['GET'])
def get_all_components():
    """
    Get list of all components in the database.
    
    Returns:
        JSON response with list of all components
    """
    try:
        names = get_names()
        metadata = get_metadata()
        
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
                "image_url": f"/comp-sherlock-api/component-image/{component_name}",
                "metadata": component_meta
            })
        
        return jsonify({
            "success": True,
            "total": len(components),
            "components": components
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@components_bp.route('/comp-sherlock-api/component-image/<filename>')
def get_component_image(filename):
    """
    Serve component images from the data directory.
    
    Args:
        filename: Name of the image file
        
    Returns:
        Image file
    """
    try:
        return send_from_directory(DATA_DIR, filename)
    except Exception as e:
        return jsonify({"error": "Image not found"}), 404


@components_bp.route('/comp-sherlock-api/delete-component', methods=['DELETE'])
def delete_component():
    """
    Delete a component (password protected) with async embedding removal.
    
    JSON body:
        filename: Name of component file to delete
        password: Deletion password
        
    Returns:
        JSON response with success status
    """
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
        metadata = get_metadata()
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


@components_bp.route('/comp-sherlock-api/update-component', methods=['PUT'])
def update_component():
    """
    Update component metadata and optionally rename file.
    
    JSON body:
        old_filename: Current filename
        name: New component name
        type: New component type
        description: New description
        
    Returns:
        JSON response with success status and updated component
    """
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
        metadata = get_metadata()
        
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
