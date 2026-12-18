
from collections import deque
from math import hypot


class GestureRecognizer:
    def __init__(self, wave_history=12):
        self.wave_histories = {}
        self.wave_history = wave_history

    @staticmethod
    def _distance(first, second):
        return hypot(
            first[0] - second[0],
            first[1] - second[1],
        )

    @classmethod
    def _is_ok_shape(cls, landmarks):
        palm_width = cls._distance(
            landmarks[5],
            landmarks[17],
        )

        if palm_width == 0:
            return False

        thumb_index_distance = cls._distance(
            landmarks[4],
            landmarks[8],
        )

        return thumb_index_distance < palm_width * 0.25

    def _is_waving(self, hand):
        label = hand["label"]
        wrist_x = hand["landmarks"][0][0]

        history = self.wave_histories.setdefault(
            label,
            deque(maxlen=self.wave_history),
        )
        history.append(wrist_x)

        if len(history) < 6:
            return False

        positions = list(history)

        directions = [
            1 if positions[index] - positions[index - 1] > 0.005
            else -1 if positions[index] - positions[index - 1] < -0.005
            else 0
            for index in range(1, len(positions))
        ]

        changes = sum(
            directions[index] != directions[index - 1]
            and directions[index] != 0
            and directions[index - 1] != 0
            for index in range(1, len(directions))
        )

        movement = max(positions) - min(positions)

        return changes >= 2 and movement > 0.08

    def recognize(self, hand, finger_data):
        landmarks = hand["landmarks"]
        fingers = [bool(value) for value in finger_data["fingers"]]

        if len(fingers) != 5 or len(landmarks) != 21:
            return "UNKNOWN"

        thumb, index, middle, ring, pinky = fingers

        if (
            thumb
            and index
            and pinky
            and not middle
            and not ring
        ):
            return "I LOVE YOU"

        if (
            index
            and pinky
            and not thumb
            and not middle
            and not ring
        ):
            return "ROCK"

        if (
            self._is_ok_shape(landmarks)
            and middle
            and ring
            and pinky
        ):
            return "PERFECT"

        if (
            self._is_ok_shape(landmarks)
            and not middle
            and not ring
            and not pinky
        ):
            return "OK"

        if all(fingers):
            return (
                "GOODBYE"
                if self._is_waving(hand)
                else "OPEN PALM"
            )

        if (
            thumb
            and pinky
            and not index
            and not middle
            and not ring
        ):
            return "CALL ME"

        if not any(fingers):
            return "FIST"

        if thumb and not any([index, middle, ring, pinky]):
            return "THUMBS UP"

        if index and middle and not any([thumb, ring, pinky]):
            return "PEACE"

        if index and not any([thumb, middle, ring, pinky]):
            return "POINTING"

        return "UNKNOWN"
