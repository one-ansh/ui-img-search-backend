# app/services/catalog_service.py
"""
Dynamic component catalog service.
Scans existing_components directory to provide up-to-date component list.
"""
import os
from config import DATA_DIR

# Supported image extensions
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}


def get_component_catalog() -> list:
    """
    Get list of all component names from existing_components directory.
    Dynamically scans directory on each call to ensure catalog is current.
    
    Returns:
        List of component filenames (e.g., ['BLCalculator-mobile.png', ...])
    """
    if not os.path.exists(DATA_DIR):
        print(f"[Catalog] Warning: DATA_DIR not found: {DATA_DIR}")
        return []
    
    components = []
    for filename in os.listdir(DATA_DIR):
        ext = os.path.splitext(filename)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            components.append(filename)
    
    components.sort()
    print(f"[Catalog] Loaded {len(components)} components from {DATA_DIR}")
    return components


def get_component_names_clean() -> list:
    """
    Get component names without file extensions for cleaner LLM prompts.
    
    Returns:
        List of component names without extensions
    """
    catalog = get_component_catalog()
    return [os.path.splitext(name)[0] for name in catalog]


def find_component_file(component_name: str) -> str:
    """
    Find the actual filename for a component name.
    Handles cases where LLM returns name without extension.
    
    Args:
        component_name: Component name (with or without extension)
        
    Returns:
        Full filename if found, None otherwise
    """
    catalog = get_component_catalog()
    
    # Exact match
    if component_name in catalog:
        return component_name
    
    # Try adding common extensions
    name_lower = component_name.lower()
    for comp in catalog:
        comp_lower = comp.lower()
        comp_base = os.path.splitext(comp_lower)[0]
        
        if name_lower == comp_lower or name_lower == comp_base:
            return comp
    
    return None
