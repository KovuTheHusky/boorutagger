from contextlib import asynccontextmanager
import io
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as rt
import pandas as pd
from PIL import Image, UnidentifiedImageError

# --- CONFIGURATION ---
MODEL_REPO = os.getenv("MODEL_REPO", "toynya/Z3D-E621-Convnext")
MODEL_FILE = os.getenv("MODEL_FILE", "model.onnx")
TAGS_FILE = os.getenv("TAGS_FILE", "tags-selected.csv")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "448"))
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.40"))
# ---------------------

model_session = None
tag_names = []


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model_session, tag_names
    print(
        f"Downloading/Loading e621 model ({MODEL_REPO}) and tags... "
        "this may take a minute on first run.",
        flush=True,
    )

    model_path = hf_hub_download(MODEL_REPO, MODEL_FILE)
    tags_path = hf_hub_download(MODEL_REPO, TAGS_FILE)

    df = pd.read_csv(tags_path)
    tag_names = df["name"].tolist()

    model_session = rt.InferenceSession(
        model_path, providers=["CPUExecutionProvider"]
    )
    print(f"Model loaded and ready! ({len(tag_names)} tags)", flush=True)
    yield


app = FastAPI(title="e621 Local AI Tagger", lifespan=lifespan)


def prepare_image(image: Image.Image) -> np.ndarray:
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[-1])
        image = background
    else:
        image = image.convert("RGB")

    max_dim = max(image.size)
    padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    padded.paste(
        image, ((max_dim - image.size[0]) // 2, (max_dim - image.size[1]) // 2)
    )

    resized = padded.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    img_array = np.array(resized, dtype=np.float32)
    img_array = img_array[:, :, ::-1]
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def run_inference(image_bytes: bytes, threshold: float) -> dict[str, float]:
    image = Image.open(io.BytesIO(image_bytes))
    tensor = prepare_image(image)

    input_name = model_session.get_inputs()[0].name
    preds = model_session.run(None, {input_name: tensor})[0][0]

    results = {
        tag_names[i]: float(score)
        for i, score in enumerate(preds)
        if score >= threshold
    }
    return dict(sorted(results.items(), key=lambda item: item[1], reverse=True))


@app.get("/health")
async def health():
    if model_session is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {
        "status": "ok",
        "model": MODEL_REPO,
        "tags_loaded": len(tag_names),
    }


@app.post("/tag")
async def tag_image(
    file: UploadFile = File(...),
    threshold: float = Form(DEFAULT_THRESHOLD),
):
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    image_bytes = await file.read()
    try:
        sorted_results = await run_in_threadpool(
            run_inference, image_bytes, threshold
        )
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid image."
        ) from exc

    return {"tags": sorted_results}
