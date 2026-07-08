from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import ensure_runtime_dirs, settings
from .database import init_db
from .routers import datasets, detection, model_versions, stats


def create_app() -> FastAPI:
    ensure_runtime_dirs()
    init_db()

    app = FastAPI(
        title="Water Surface Trash Detection API",
        description="YOLO-based detection system for public aerial water-surface trash datasets.",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount("/media/uploads", StaticFiles(directory=str(settings.upload_dir)), name="uploads")
    app.mount("/media/outputs", StaticFiles(directory=str(settings.output_dir)), name="outputs")
    app.include_router(stats.router)
    app.include_router(datasets.router)
    app.include_router(model_versions.router)
    app.include_router(detection.router)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "classes": settings.class_names}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
