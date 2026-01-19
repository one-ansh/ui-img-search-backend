# app/config.py
"""
Configuration module for the UI Image Search Backend.
Contains all configuration constants and environment variables.
"""
import os

# === DIRECTORIES ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../data/existing_components")
UPLOAD_DIR = os.path.join(BASE_DIR, "../data/uploads")

# === FILES ===
EMB_FILE = os.path.join(BASE_DIR, "../data/image_embeddings.npy")
NAMES_FILE = os.path.join(BASE_DIR, "../data/image_names.npy")
METADATA_FILE = os.path.join(BASE_DIR, "../data/component_metadata.json")

# === MODEL CONFIGURATION ===
MODEL_NAME = "clip-ViT-B-32"
IMG_SIZE = 224

# === SECURITY ===
# Load deletion password from environment variable
DELETION_PASSWORD = os.getenv("DELETION_PASSWORD", "ansh123")

# Warn if using default password
if DELETION_PASSWORD == "ansh123":
    print("⚠️  WARNING: Using default deletion password. Set DELETION_PASSWORD in .env for production!")

# === AI FINDER CONFIGURATION ===
AI_FINDER_PASSWORD = os.getenv("AI_FINDER_PASSWORD", "ansh123")

# LLM API Keys (set in .env file)
# GOOGLE_API_KEY - For Google Gemini
# OPENAI_API_KEY - For OpenAI GPT-4o
# ANTHROPIC_API_KEY - For Anthropic Claude

# === FILE UPLOAD ===
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

