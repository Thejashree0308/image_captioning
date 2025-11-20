from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io

from .model import load_caption_model, generate_caption

app = FastAPI(title="Image Captioning API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

caption_model = load_caption_model()


@app.get("/")
async def root():
    return {"message": "Image Captioning API is running"}


@app.post("/caption")
async def caption_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read image") from exc

    try:
        caption = generate_caption(caption_model, image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Error generating caption") from exc

    return JSONResponse({"caption": caption})
