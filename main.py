
import cv2
from pathlib import Path
from time import monotonic, perf_counter

from src.face_detector import FaceDetector
from src.age_estimator import AgeEstimator
from src.hand.hand_detector import HandDetector
from src.hand.finger_counter import FingerCounter
from src.hand.gesture_recognizer import GestureRecognizer
from src.hand.speech_engine import SpeechEngine


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
HAND_MODEL_PATH = MODEL_DIR / "gesture" / "hand_landmarker.task"

WINDOW_NAME = "AI Vision - Face & Hand Recognition"

GESTURE_TRANSLATIONS = {
    "THUMBS UP": "Bagus!",
    "OPEN PALM": "Halo!",
    "PEACE": "Damai!",
    "FIST": "Semangat!",
    "POINTING": "Lihat itu!",
    "OK": "Oke!",
    "CALL ME": "Hubungi saya!",
    "ROCK": "Rock on!",
    "PERFECT": "Sempurna!",
    "STOP": "Berhenti!",
    "GOODBYE": "Sampai jumpa!",
    "I LOVE YOU": "Aku sayang kamu!",
}

GESTURE_STABILITY_DURATION = 0.5
SPEECH_COOLDOWN = 2.0
SPEECH_REPEAT_INTERVAL = 3.0
MIN_HAND_CONFIDENCE = 0.6


def draw_face(frame, coordinates, prediction):
    x1, y1, x2, y2 = coordinates
    color = (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cv2.putText(
        frame,
        f"Age: {prediction['age_range']}",
        (x1, max(y1 - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )


def process_faces(frame, face_detector, age_estimator):
    faces = face_detector.detect(frame)

    for coordinates in faces:
        x1, y1, x2, y2 = coordinates
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        prediction = age_estimator.predict(face)
        draw_face(frame, coordinates, prediction)

    return len(faces)


def draw_hand_information(frame, hand, finger_data, gesture):
    height, width = frame.shape[:2]
    x, y, _ = hand["landmarks"][0]

    position = (
        max(10, int(x * width)),
        min(height - 20, int(y * height) + 55),
    )

    confidence = hand.get("confidence", 0.0) * 100

    label = (
        f"{hand['label']} | "
        f"Fingers: {finger_data['count']} | "
        f"{gesture} | "
        f"{confidence:.0f}%"
    )

    cv2.putText(
        frame,
        label,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 180, 0),
        2,
    )


def process_hands(
    frame,
    hand_detector,
    finger_counter,
    gesture_recognizer,
):
    hands = hand_detector.detect(frame)
    hand_detector.draw(frame, hands)

    detected_gestures = []

    for hand in hands:
        confidence = hand.get("confidence", 0.0)

        if confidence < MIN_HAND_CONFIDENCE:
            continue

        finger_data = finger_counter.count(hand)

        gesture = gesture_recognizer.recognize(
            hand,
            finger_data,
        )

        translation = GESTURE_TRANSLATIONS.get(
            gesture,
            "Gesture belum dikenali",
        )

        draw_hand_information(
            frame,
            hand,
            finger_data,
            gesture,
        )

        detected_gestures.append({
            "gesture": gesture,
            "translation": translation,
            "hand": hand["label"],
            "confidence": confidence,
        })

    return detected_gestures


def draw_translation(frame, translation):
    height, width = frame.shape[:2]
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, height - 90),
        (width, height),
        (20, 20, 20),
        cv2.FILLED,
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame,
    )

    cv2.putText(
        frame,
        "TRANSLATION",
        (20, height - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
    )

    cv2.putText(
        frame,
        translation,
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
    )


def update_speech(
    detected_gestures,
    speech_engine,
    speech_state,
):
    current_time = monotonic()

    if not detected_gestures:
        speech_state["candidate"] = None
        speech_state["candidate_since"] = None
        speech_state["last_translation"] = None
        return None

    active_gesture = max(
        detected_gestures,
        key=lambda item: item["confidence"],
    )

    gesture = active_gesture["gesture"]
    translation = active_gesture["translation"]

    if gesture == "UNKNOWN":
        speech_state["candidate"] = None
        speech_state["candidate_since"] = None
        return "Gesture belum dikenali"

    if gesture != speech_state["candidate"]:
        speech_state["candidate"] = gesture
        speech_state["candidate_since"] = current_time
        return translation

    stable_duration = (
        current_time - speech_state["candidate_since"]
    )

    if stable_duration < GESTURE_STABILITY_DURATION:
        return translation

    same_gesture = (
        translation == speech_state["last_translation"]
    )

    required_interval = (
        SPEECH_REPEAT_INTERVAL
        if same_gesture
        else SPEECH_COOLDOWN
    )

    elapsed = (
        current_time - speech_state["last_speech_time"]
    )

    if elapsed < required_interval:
        return translation

    speech_engine.speak(translation)

    speech_state["last_translation"] = translation
    speech_state["last_speech_time"] = current_time

    return translation


def draw_dashboard(
    frame,
    face_count,
    hand_count,
    fps,
    translation,
):
    cv2.putText(
        frame,
        f"Faces: {face_count} | Hands: {hand_count} | FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )

    if translation:
        draw_translation(frame, translation)


def run_camera(
    face_detector,
    age_estimator,
    hand_detector,
    finger_counter,
    gesture_recognizer,
    speech_engine,
):
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Unable to access webcam")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    previous_time = perf_counter()

    speech_state = {
        "candidate": None,
        "candidate_since": None,
        "last_translation": None,
        "last_speech_time": 0.0,
    }

    try:
        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            face_count = process_faces(
                frame,
                face_detector,
                age_estimator,
            )

            detected_gestures = process_hands(
                frame,
                hand_detector,
                finger_counter,
                gesture_recognizer,
            )

            translation = update_speech(
                detected_gestures,
                speech_engine,
                speech_state,
            )

            current_time = perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time

            fps = 1 / elapsed if elapsed > 0 else 0

            draw_dashboard(
                frame,
                face_count,
                len(detected_gestures),
                fps,
                translation,
            )

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        hand_detector.close()
        speech_engine.close()
        cv2.destroyAllWindows()


def main():
    face_detector = FaceDetector(MODEL_DIR)
    age_estimator = AgeEstimator(MODEL_DIR)

    hand_detector = HandDetector(HAND_MODEL_PATH)
    finger_counter = FingerCounter()
    gesture_recognizer = GestureRecognizer()
    speech_engine = SpeechEngine()

    run_camera(
        face_detector,
        age_estimator,
        hand_detector,
        finger_counter,
        gesture_recognizer,
        speech_engine,
    )


if __name__ == "__main__":
    main()
