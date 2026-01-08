# app/services/metadata_service.py
"""
Metadata Service Module.
Handles component metadata storage and retrieval.
"""
import json
import os
from config import METADATA_FILE

# Global metadata dictionary
metadata = {}


def load_metadata():
    """
    Load component metadata from JSON file.
    
    Returns:
        dict: Metadata dictionary
    """
    global metadata
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    return metadata


def save_metadata():
    """
    Save component metadata to JSON file.
    """
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)


def get_metadata():
    """
    Get the current metadata dictionary.
    
    Returns:
        dict: Current metadata
    """
    return metadata
