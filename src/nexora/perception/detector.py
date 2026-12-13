"""Open-vocabulary object detection with a pretrained OWLv2 model (no training).

Give it an image and text like "a red cube"; it returns a bounding box for each query.
Model: google/owlv2-base-patch16-ensemble (Apache-2.0), downloaded from Hugging Face
on first use (~600 MB) and cached afterwards.
"""

from dataclasses import dataclass

import numpy as np

DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"


@dataclass(frozen=True)
class Detection:
    query: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2


class OpenVocabDetector:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None) -> None:
        # Imported here so the rest of NEXORA works without the optional vision packages.
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = model_id
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(
        self, rgb: np.ndarray, queries: list[str], threshold: float = 0.1
    ) -> dict[str, Detection | None]:
        """Return the highest-scoring box for each query (None if below threshold).

        Every box is scored against every query independently. (The library's default
        post-processing gives each box only its single best label, so two similar queries
        such as "a blue cube" and "a green square" would compete and one could be lost.)
        """
        from PIL import Image

        image = Image.fromarray(rgb)
        inputs = self.processor(text=[queries], images=image, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self.model(**inputs)
        scores = self._torch.sigmoid(outputs.logits[0]).cpu().numpy()  # boxes x queries
        boxes = outputs.pred_boxes[0].cpu().numpy()  # centre x, centre y, width, height (0-1)
        # OWLv2 pads images to a square, so boxes are relative to the longer side.
        side = max(image.size)

        best: dict[str, Detection | None] = {}
        for qi, query in enumerate(queries):
            i = int(scores[:, qi].argmax())
            score = float(scores[i, qi])
            if score < threshold:
                best[query] = None
                continue
            cx, cy, w, h = boxes[i] * side
            box = (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))
            best[query] = Detection(query, score, box)
        return best
