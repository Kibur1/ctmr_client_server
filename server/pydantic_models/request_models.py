from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Union, Dict
from enum import Enum


class CCTAAnalysisRequest(BaseModel):
    input: Union[str, List[str]]
    model: str | None = None
    encoding_format: str = "float"

    def is_valid_input(self) -> bool:
        """Check if the input is either a URL or base64 encoded image."""
        if isinstance(self.input, str):
            return self._is_valid_image_input(self.input)
        return len(self.input) > 0 and all(
            isinstance(url, str) and self._is_valid_image_input(url)
            for url in self.input
        )

    def _is_valid_image_input(self, input_str: str) -> bool:
        """Validate if input is URL or base64."""
        return input_str.startswith(("http://", "https://")) or input_str.startswith(
            ("data:image/", "base64:")
        )

    def get_image_inputs(self) -> List[str]:
        """Extract image inputs from the request."""
        if not self.is_valid_input():
            raise ValueError("Invalid image input format")

        if isinstance(self.input, str):
            return [self.input]
        return self.input


# ----------------- Chat Completion -----------------
class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ContentItem(BaseModel):
    type: str
    text: Optional[str] = None
    image_url: Optional[Dict[str, str]] = None


class Message(BaseModel):
    role: str
    content: Union[str, List[ContentItem]]


# ----------------- End Embeddings -----------------
