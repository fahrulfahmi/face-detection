
from math import acos, degrees, dist


class FingerCounter:
    FINGER_JOINTS = (
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )

    THUMB_JOINTS = (2, 3, 4)

    MIN_EXTENSION_ANGLE = 150
    MIN_THUMB_ANGLE = 140
    EXTENSION_DISTANCE_RATIO = 1.05
    THUMB_DISTANCE_RATIO = 1.12

    @staticmethod
    def _angle(first, middle, last):
        first_vector = (
            first[0] - middle[0],
            first[1] - middle[1],
            first[2] - middle[2],
        )
        last_vector = (
            last[0] - middle[0],
            last[1] - middle[1],
            last[2] - middle[2],
        )

        first_length = sum(value ** 2 for value in first_vector) ** 0.5
        last_length = sum(value ** 2 for value in last_vector) ** 0.5

        if not first_length or not last_length:
            return 0

        cosine = sum(
            first_vector[index] * last_vector[index]
            for index in range(3)
        ) / (first_length * last_length)

        return degrees(acos(max(-1.0, min(1.0, cosine))))

    @classmethod
    def _is_finger_open(cls, landmarks, joints):
        mcp, pip, dip, tip = joints

        angle = cls._angle(
            landmarks[mcp],
            landmarks[pip],
            landmarks[dip],
        )

        tip_distance = dist(
            landmarks[0],
            landmarks[tip],
        )

        pip_distance = dist(
            landmarks[0],
            landmarks[pip],
        )

        return (
            angle >= cls.MIN_EXTENSION_ANGLE
            and tip_distance > pip_distance * cls.EXTENSION_DISTANCE_RATIO
        )

    @classmethod
    def _is_thumb_open(cls, landmarks):
        mcp, ip, tip = cls.THUMB_JOINTS

        angle = cls._angle(
            landmarks[mcp],
            landmarks[ip],
            landmarks[tip],
        )

        tip_distance = dist(
            landmarks[tip],
            landmarks[5],
        )

        ip_distance = dist(
            landmarks[ip],
            landmarks[5],
        )

        return (
            angle >= cls.MIN_THUMB_ANGLE
            and tip_distance > ip_distance * cls.THUMB_DISTANCE_RATIO
        )

    def count(self, hand):
        landmarks = hand["landmarks"]

        fingers = [
            self._is_thumb_open(landmarks),
            *[
                self._is_finger_open(landmarks, joints)
                for joints in self.FINGER_JOINTS
            ],
        ]

        return {
            "count": sum(fingers),
            "fingers": fingers,
        }
