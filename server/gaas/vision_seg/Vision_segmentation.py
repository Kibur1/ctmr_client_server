import base64
import io
import logging
import time
import uuid
from typing import Dict, Any

import requests
import torch
from PIL import Image

from gaas.model_manager.model_manager import ModelManager
from pydantic_models.request_models import CCTAAnalysisRequest

logger = logging.getLogger(__name__)


class VisionSegmentation:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.model = model_manager.model
        self.processor = model_manager.processor
        self.device = model_manager.device

    def _load_image_from_input(self, image_input: str) -> Image.Image:
        if image_input.startswith("http://") or image_input.startswith("https://"):
            response = requests.get(image_input, timeout=10)
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content)).convert("RGB")

        if image_input.startswith("data:image/"):
            image_data = image_input.split(",", 1)[1]
            image_bytes = base64.b64decode(image_data)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if image_input.startswith("base64:"):
            image_data = image_input.split("base64:", 1)[1]
            image_bytes = base64.b64decode(image_data)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")

        raise ValueError("Unsupported image input format")

    def _prepare_inputs(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        inputs = self.processor(images=image, return_tensors="pt")
        prepared = {}
        model_dtype = next(self.model.parameters()).dtype
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                prepared[k] = v.to(self.device, dtype=model_dtype)
            else:
                prepared[k] = v

        return prepared

    def generate(self, request: CCTAAnalysisRequest) -> Dict[str, Any]:
        try:
            image_input = request.get_image_inputs()[0]
            image = self._load_image_from_input(image_input)

            inputs = self._prepare_inputs(image)

            with torch.no_grad():
                outputs = self.model(**inputs)

            logits = outputs.logits
            pred_mask_tensor = torch.argmax(logits, dim=1)[0].cpu()

            pred_mask = pred_mask_tensor.tolist()

            id2label = getattr(self.model.config, "id2label", {})
            id2label = {int(k): v for k, v in id2label.items()} if id2label else {}

            unique_class_ids = torch.unique(pred_mask_tensor).tolist()
            unique_class_ids = [int(x) for x in unique_class_ids]

            classes_present = []
            for class_id in unique_class_ids:
                pixel_count = int((pred_mask_tensor == class_id).sum().item())
                classes_present.append(
                    {
                        "id": class_id,
                        "label": id2label.get(class_id, f"class_{class_id}"),
                        "pixel_count": pixel_count,
                    }
                )

            return {
                "id": f"seg-{uuid.uuid4()}",
                "object": "ccta.segmentation",
                "created": int(time.time()),
                "model": request.model,
                "width": image.width,
                "height": image.height,
                "labels": {str(k): v for k, v in id2label.items()},
                "classes_present": classes_present,
                "mask": pred_mask,
            }

        except Exception as e:
            logger.error(f"Segmentation inference failed: {str(e)}", exc_info=True)
            raise