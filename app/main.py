import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from app.config import settings
from app.database.connection import engine, Base
from app.routes import machines, inference, detection, utilization, roi_editor, camera_sessions, live_stream
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Creating database tables if they do not exist...")
try:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE machine_status ADD COLUMN IF NOT EXISTS video_url VARCHAR;"))
        conn.execute(text("ALTER TABLE machine_status ADD COLUMN IF NOT EXISTS detected_at TIMESTAMPTZ;"))
        conn.execute(text("ALTER TABLE machine_status ADD COLUMN IF NOT EXISTS camera_status VARCHAR DEFAULT 'offline';"))
        conn.execute(text("ALTER TABLE machine_utilization ADD COLUMN IF NOT EXISTS offline_time FLOAT DEFAULT 0.0;"))
        conn.execute(text("ALTER TABLE machine_utilization ADD COLUMN IF NOT EXISTS total_time FLOAT DEFAULT 0.0;"))
        conn.execute(text("ALTER TABLE machine_utilization ADD COLUMN IF NOT EXISTS product_count INTEGER DEFAULT 0;"))
    logger.info("Tables created or verified successfully.")
except Exception as e:
    logger.error("Failed to create tables. Database might be unreachable.")
    logger.error(str(e))

app = FastAPI(
    title="Machine Monitoring Dashboard API",
    description="Backend API for monitoring machine statuses with YOLO inference",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL] if settings.FRONTEND_URL != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("app/static", exist_ok=True)
os.makedirs("app/static/videos", exist_ok=True)
app.mount("/static", StaticFiles(directory="app/static"), name="static")
app.mount("/api/static", StaticFiles(directory="app/static"), name="static_api")

app.include_router(machines.router)
app.include_router(inference.router)
app.include_router(detection.router)
app.include_router(utilization.router)
app.include_router(roi_editor.router)
app.include_router(camera_sessions.router)
app.include_router(live_stream.router)


@app.on_event("startup")
async def startup_event():
    from app.ml.yolo import predictor
    try:
        predictor.load_model(
            model_path=settings.YOLO_MODEL_PATH,
            device=settings.YOLO_DEVICE,
        )
    except Exception as e:
        logger.error(f"YOLO model load failed at startup: {e}")
        logger.warning(
            "Machine status API will continue to work. "
            "Inference endpoints (POST /api/inference/*) will return 503 until the model is available."
        )


@app.get("/", summary="Root API endpoint")
def read_root():
    return {"message": "Machine Monitoring API is running"}


@app.get("/health", summary="Health check endpoint")
def health_check():
    return {"status": "ok"}
