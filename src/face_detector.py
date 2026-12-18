
import cv2
import numpy as np
from pathlib import Path


class FaceDetector:
    def __init__(self, model_dir: Path):
        proto = model_dir / "deploy.prototxt"
        model = model_dir / "res10_300x300_ssd_iter_140000.caffemodel"

        self.net = cv2.dnn.readNetFromCaffe(
            str(proto),
            str(model),
        )

    def detect(self, frame):
        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []

        for index in range(detections.shape[2]):
            confidence = float(detections[0, 0, index, 2])

            if confidence < 0.65:
                continue

            box = detections[0, 0, index, 3:7] * np.array(
                [width, height, width, height]
            )

            x1, y1, x2, y2 = box.astype(int)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            faces.append((x1, y1, x2, y2))

        return faces
