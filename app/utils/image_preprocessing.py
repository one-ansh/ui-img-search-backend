# app/utils/image_preprocessing.py
"""
Image Preprocessing Utilities.
Handles image preprocessing with smart padding and aspect ratio preservation.
"""
from PIL import Image
from config import ALLOWED_EXTENSIONS


def allowed_file(filename):
    """
    Check if a filename has an allowed extension.
    
    Args:
        filename (str): The filename to check
        
    Returns:
        bool: True if file extension is allowed, False otherwise
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image_with_padding(image_path, target_size=224):
    """
    Advanced preprocessing with aspect ratio preservation and smart padding.
    Uses edge color blurring to avoid confusing CLIP with artificial white borders.
    
    Args:
        image_path (str): Path to the image file
        target_size (int): Target size for the square output image (default: 224)
        
    Returns:
        PIL.Image: Preprocessed image as RGB PIL Image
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
