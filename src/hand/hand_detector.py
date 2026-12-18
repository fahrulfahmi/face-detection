
from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp


class HandDetector:
    CONNECTIONS = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    )

    def __init__(
        self,
        model_path: str | Path = "models/gesture/hand_landmarker.task",
        max_hands: int = 2,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.6,
    ):
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand Landmarker model not found: {model_path}"
            )

        base_options = mp.tasks.BaseOptions(
            model_asset_path=str(model_path.resolve())
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
        self.last_timestamp_ms = 0

    def detect(self, frame):
        timestamp_ms = monotonic_ns() // 1_000_000
        self.last_timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1,
        )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            self.last_timestamp_ms,
        )

        hands = []

        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[index][0]

            hands.append({
                "landmarks": [
                    (point.x, point.y, point.z)
                    for point in landmarks
                ],
                "label": handedness.category_name,
                "confidence": handedness.score,
            })

        return hands

    def draw(self, frame, hands):
        height, width = frame.shape[:2]

        for hand in hands:
            points = [
                (int(x * width), int(y * height))
                for x, y, _ in hand["landmarks"]
            ]

            for start, end in self.CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2,
                )

            for point in points:
                cv2.circle(
                    frame,
                    point,
                    4,
                    (255, 0, 255),
                    cv2.FILLED,
                )

    def close(self):
        self.landmarker.close()
