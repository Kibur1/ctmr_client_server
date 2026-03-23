import os
import logging
import time
import torch
import subprocess
import threading
from transformers import (
    AutoModelForCausalLM,
    AutoModel,
    AutoProcessor,
    AutoImageProcessor,
    AutoConfig,
    pipeline,
)
from gliner import GLiNER
from model_utils.model_config import get_model_config
from gaas.model_manager.model_files_manager import ModelFilesManager
from globals.globals import set_server_status
from gaas.model_manager.loaders.vision_loader import VisionModelLoader

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Singleton class that manages model, tokenizer, and device settings.
    Centralizes all model-related initialization and configuration.
    """

    _instance = None
    _initialized = False
    _model = None
    _tokenizer = None
    _pipe = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            # Initialize device once during instance creation
            cls._instance._device = cls._instance._get_device_config()
        return cls._instance

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _get_device_config(self):
        """Get device configuration from environment variables."""
        device_str = os.environ.get("MODEL_DEVICE", "")
        if not device_str:
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        try:
            if device_str.startswith("cuda") and not torch.cuda.is_available():
                logger.warning(
                    f"CUDA specified but GPU not available, falling back to CPU"
                )
                return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            return torch.device(device_str)
        except Exception as e:
            logger.warning(
                f"Invalid device '{device_str}' specified, falling back to default. Error: {e}"
            )
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



    def initialize_model(self):
        """Initialize the model, tokenizer, and pipeline if not already initialized."""
        if self._initialized:
            logger.debug("Model already initialized, skipping initialization")
            return

        logger.info("Initializing model!")
        try:
            model_files_manager = ModelFilesManager()
            model_files_path = model_files_manager.get_model_files_path()
            model_kwargs = {
                "device_map": "auto",
                "low_cpu_mem_usage": True,
                # "torch_dtype": torch.float16,
                # "use_safetensors": True,
                "use_auth_token": False,
                "local_files_only": False,
                "trust_remote_code": True,
            }

            model_config = get_model_config()
            # Initializing the model based on model type
            model_type = model_config.get("type")
            if model_type == "segmentation":
                return self.initialize_segmentation_model(model_files_path, **model_kwargs)
            return False

        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            set_server_status("Model initialization FAILED")
            raise

    def initialize_segmentation_model(self, model_files_path, **model_kwargs):
        """Initialize a vision or vision-language model."""
        try:
            vision_loader = VisionModelLoader(self)
            success = vision_loader.load_vision_model(model_files_path, model_kwargs)

            if success:
                self._model = vision_loader.model
                self._processor = vision_loader.processor
                self._initialized = True
                logger.info("Vision segmentation Model loaded successfully")
                return True

        except Exception as e:
            logger.error(f"Failed to initialize segmentation model: {e}")
            raise

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def pipe(self):
        return self._pipe

    @property
    def device(self):
        return self._device

    @property
    def processor(self):
        return self._processor


class GPUMonitor(threading.Thread):
    def __init__(self):
        super().__init__()
        self.running = True
        self.readings = []

    def run(self):
        while self.running:
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ]
                )
                reading = output.decode("utf-8").strip()
                self.readings.append(reading)
                logger.info(f"GPU Status during load: {reading}")
            except Exception as e:
                logger.error(f"Failed to get GPU stats: {e}")
            time.sleep(1)

    def stop(self):
        self.running = False
