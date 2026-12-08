import base64
import io
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
from sentence_transformers import SentenceTransformer

app = FastAPI(title="ServiceVibe Embedding API")

text_model = SentenceTransformer("all-MiniLM-L6-v2")
image_model = SentenceTransformer("clip-ViT-B-32")

class TextRequest(BaseModel):
    text: str

class ImageRequest(BaseModel):
    image_base64: str

@app.post("/embed/text")
def embed_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    vec = text_model.encode(req.text, normalize_embeddings=True).tolist()
    return {"vector": vec, "model_version": "all-MiniLM-L6-v2"}

@app.post("/embed/image")
def embed_image(req: ImageRequest):
    try:
        img_bytes = base64.b64decode(req.image_base64)
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        vec = image_model.encode(image, normalize_embeddings=True).tolist()
        return {"vector": vec, "model_version": "clip-vit-base-patch32"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")