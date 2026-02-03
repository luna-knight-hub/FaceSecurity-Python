import cv2
import threading

class RTSPStream:
    def __init__(self, url):
        self.stream = cv2.VideoCapture(url)
        self.success, self.frame = self.stream.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            self.success, frame = self.stream.read()
            if self.success: self.frame = frame

    def stop(self):
        self.stopped = True
        self.stream.release()
