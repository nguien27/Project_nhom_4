# web/main.py
from pathlib import Path
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.preprocessing import preprocess_image_for_inference
from src.infer import (
    load_model_once,
    load_class_names_once,
    predict_topk,
    predict_with_gradcam,
    predict_with_scorecam
)

# =====================================================
# PATH
# =====================================================
APP_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).parent
STATIC_DIR = WEB_ROOT / "static"

MODEL_META_PATH = APP_ROOT / "models" / "model_meta.json"
CLASS_PATH = APP_ROOT / "models" / "class_names.json"

# =====================================================
# LOAD META
# =====================================================
with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
    MODEL_META = json.load(f)

# =====================================================
# FASTAPI
# =====================================================
app = FastAPI(title="Bean Leaf AI Dashboard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = None

@app.on_event("startup")
def startup():
    global CLASS_NAMES
    CLASS_NAMES = load_class_names_once(str(CLASS_PATH))

# =====================================================
# ROUTES
# =====================================================
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = "resnet50"
):
    print("📥 model_name nhận được:", model_name)
    print("📦 MODEL_META keys:", MODEL_META.keys())

    if model_name not in MODEL_META:
        raise HTTPException(400, "Model không hợp lệ")

    img_bytes = await file.read()
    meta = MODEL_META[model_name]

    x = preprocess_image_for_inference(
        img_bytes,
        target_size=(224, 224),
        model_type=model_name
    )

    model = load_model_once(
        str(APP_ROOT / meta["model_path"])
    )

    return predict_with_scorecam(model, x, CLASS_NAMES)

# =====================================================
# STATIC
# =====================================================
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/", StaticFiles(directory=STATIC_DIR), name="root-static")
