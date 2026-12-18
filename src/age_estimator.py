
import cv2
import numpy as np
from pathlib import Path


class AgeEstimator:
    AGE_BUCKETS = [
        "0-2",
        "4-6",
        "8-12",
        "15-20",
        "25-32",
        "38-43",
        "48-53",
        "60-100",
    ]

    AGE_MEAN = (78.4263377603, 87.7689143744, 114.895847746)

    def __init__(self, model_dir: Path):
        proto = model_dir / "age_deploy.prototxt"
        model = model_dir / "age_net.caffemodel"

        self.net = cv2.dnn.readNetFromCaffe(
            str(proto),
            str(model),
        )

    def predict(self, face):
        blob = cv2.dnn.blobFromImage(
            face,
            1.0,
            (227, 227),
            self.AGE_MEAN,
            swapRB=False,
            crop=False,
        )

        self.net.setInput(blob)

        predictions = self.net.forward()[0]
        index = int(np.argmax(predictions))

        return {
            "age_range": self.AGE_BUCKETS[index],
            "confidence": float(predictions[index]),
        }
