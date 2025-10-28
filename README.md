# Components Sherlock - Backend API

Flask backend with CLIP-based image similarity search using FAISS.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Download CLIP Model (One-time, requires internet)
```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('clip-ViT-B-32')"
```

### 3. Generate Embeddings
```bash
cd app
python embed_images.py
```

### 4. Start Server
```bash
# Development mode
python app.py

# Production mode
gunicorn --bind 0.0.0.0:5000 --workers 4 app:app
```

Server runs on: **http://localhost:5000**

## 📁 Structure

```
backend/
├── app/
│   ├── app.py              # Main Flask server
│   ├── embed_images.py     # Embedding generator
├── data/
│   ├── existing_components/  # Component images
│   ├── uploads/              # Temporary uploads
│   ├── image_embeddings.npy  # Generated embeddings
│   ├── image_names.npy       # Image filenames
│   └── component_metadata.json
├── requirements.txt
└── .env.example
```

## 🔧 Configuration

Create `.env` file:
```bash
DELETION_PASSWORD=your_secure_password_here
```

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/search-similar` | POST | Find similar components |
| `/api/add-component` | POST | Upload new component |
| `/api/delete-component` | DELETE | Delete component (password protected) |
| `/api/components` | GET | List all components |
| `/api/component-image/<filename>` | GET | Serve component image |

## 🧪 Testing

```bash
# Health check
curl http://localhost:5000/api/health

# Search test
curl -X POST -F "image=@test.png" http://localhost:5000/api/search-similar
```

## 📝 Notes

- Model cached at: `~/.cache/huggingface/`
- Embeddings auto-generated on component upload (async)
- CORS enabled for frontend (http://localhost:3000)
