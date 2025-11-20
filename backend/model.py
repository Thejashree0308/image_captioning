from typing import Any

import torch
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer


_MODEL_NAME = "nlpconnect/vit-gpt2-image-captioning"


class CaptioningModel:
    def __init__(self, model_name: str = _MODEL_NAME) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        self.feature_extractor = ViTImageProcessor.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.to(self.device)

    def generate(self, image: Image.Image, max_length: int = 16, num_beams: int = 4) -> str:
        pixel_values = self.feature_extractor(images=[image], return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)

        output_ids = self.model.generate(
            pixel_values,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )

        caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption


def load_caption_model() -> CaptioningModel:
    return CaptioningModel()


def generate_caption(model: Any, image: Image.Image) -> str:
    return model.generate(image)
