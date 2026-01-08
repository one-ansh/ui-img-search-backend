# app/services/index_service.py
"""
Index Service Module.
Handles FAISS index operations for efficient similarity search.
"""
import numpy as np
import faiss
import os
import sys
import subprocess
from threading import Lock, Thread
from config import EMB_FILE, NAMES_FILE, BASE_DIR
from services.embedding_service import embed_image

# Global index variables
index = None
embeddings = None
names = None
index_lock = Lock()  # Thread-safe lock for FAISS index updates


def load_index():
    """
    Load FAISS index from disk.
    
    Returns:
        bool: True if loading succeeded, False otherwise
    """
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


def get_index():
    """Get the current FAISS index."""
    return index


def get_names():
    """Get the current names array."""
    return names


def rebuild_embeddings():
    """
    Run embed_images.py to rebuild the embeddings.
    
    Returns:
        tuple: (success: bool, message: str)
    """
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
    
    Args:
        image_path (str): Path to the image file
        image_name (str): Name of the image
        
    Returns:
        tuple: (success: bool, message: str)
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
    
    Args:
        image_name (str): Name of the image to remove
        
    Returns:
        tuple: (success: bool, message: str)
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
