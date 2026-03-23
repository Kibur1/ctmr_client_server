import logging
import asyncio
import argparse
import os
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from gaas.model_manager.model_manager import ModelManager
from queue_manager.queue_manager import QueueManager
from globals import app_instance
from router.health_check_route import health_check_router
from router.queue_route import queue_router
from router.metrics_route import metrics_router
from router.status_route import status_route
from router.model_load_check_route import model_loaded_check_router
from router.gpu_status import gpu_status_router

from model_utils.download import (
    check_and_download_model_files,
)
from model_utils.model_config import get_model_config
from router.image_analyze_route import ccta_router
from gaas.vision_seg.Vision_segmentation import VisionSegmentation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Download model files
    download_success = await asyncio.to_thread(check_and_download_model_files)
    if not download_success:
        logger.error("Failed to download model files")
        yield
        return

    model_config = get_model_config()
    model_type = model_config.get("type")

    # Original Transformers-based initialization
    model_manager = ModelManager.get_instance()
    initialized = model_manager.initialize_model()
    if not initialized and model_type != "image":
        logger.error("Failed to initialize model --- Kibur")
        yield
        return

    # Initialize appropriate model class based on type
    if model_type == "vision":
        app.state.gaas = VisionGen(model_manager=model_manager)
    elif model_type == "segmentation":
        app.state.gaas = VisionSegmentation(model_manager=model_manager)
    else:
        logger.error(f"Unsupported model type: {model_type}")
        yield
        return

    # Initialize queue manager for non-vLLM models
    app.state.queue_manager = QueueManager(gaas=app.state.gaas)
    app.state.queue_manager_task = asyncio.create_task(
        app.state.queue_manager.process_jobs()
    )

    yield


app = FastAPI(lifespan=lifespan)
app.state.server_status = "initializing server"
app_instance.set_app(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    logger.error(f"Validation error: {exc}")
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"detail": exc.errors(), "body": exc.body}),
    )


app.include_router(health_check_router, prefix="/api")
app.include_router(status_route, prefix="/api")
app.include_router(queue_router, prefix="/api")
# app.include_router(reclaim_route, prefix="/api")
app.include_router(model_loaded_check_router, prefix="/api")
app.include_router(gpu_status_router, prefix="/api")
app.include_router(ccta_router, prefix="/api")

app.include_router(metrics_router)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", type=str, help="Host IP address")
    parser.add_argument("--port", default=8888, type=int, help="Port number")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument("--model_repo_id", type=str, help="Hugging Face model id")
    parser.add_argument("--model_type", type=str, help="Model type")
    parser.add_argument(
        "--model_device", type=str, help="Model Device (ex: cpu, cuda (for GPU))"
    )
    parser.add_argument("--semoss_id", type=str, help="Semoss model id")
    parser.add_argument("--no_redis", action="store_true", help="Disable Redis")
    parser.add_argument(
        "--local_files", action="store_true", help="Use local model files"
    )

    args = parser.parse_args()

    if args.model:
        os.environ["MODEL"] = args.model
    if args.model_repo_id:
        os.environ["MODEL_REPO_ID"] = args.model_repo_id
    if args.model_type:
        os.environ["MODEL_TYPE"] = args.model_type
    if args.model_device:
        os.environ["MODEL_DEVICE"] = args.model_device
    if args.semoss_id:
        os.environ["SEMOSS_ID"] = args.semoss_id

    if args.local_files:
        os.environ["LOCAL_FILES"] = "True"
    else:
        os.environ["LOCAL_FILES"] = "False"

    if args.no_redis:
        os.environ["NO_REDIS"] = "True"
    else:
        os.environ["NO_REDIS"] = "False"

    import uvicorn

    uvicorn.run("main:app", host=args.host, port=args.port, reload=False)
