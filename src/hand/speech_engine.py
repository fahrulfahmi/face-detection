
from queue import Queue, Empty, Full
from threading import Thread, Event

import pyttsx3


class SpeechEngine:
    def __init__(self, rate=160, volume=1.0):
        self.rate = rate
        self.volume = volume

        self.queue = Queue(maxsize=5)
        self.stop_event = Event()

        self.worker = Thread(
            target=self._process_queue,
            daemon=True,
        )

        self.worker.start()

    def speak(self, text):
        if not text or self.stop_event.is_set():
            return

        try:
            self.queue.put_nowait(text)
        except Full:
            return

    def _process_queue(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)

        try:
            while not self.stop_event.is_set():
                try:
                    text = self.queue.get(timeout=0.2)
                except Empty:
                    continue

                try:
                    if self.stop_event.is_set():
                        break

                    engine.say(text)
                    engine.runAndWait()
                finally:
                    self.queue.task_done()

        finally:
            engine.stop()

    def close(self):
        if self.stop_event.is_set():
            return

        self.stop_event.set()

        while True:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except Empty:
                break

        self.worker.join(timeout=5)
