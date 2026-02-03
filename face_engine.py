import cv2
import mediapipe as mp
import numpy as np
import openvino.runtime as ov

class FaceEngine:
    def __init__(self, model_path):
        # 1. Khởi tạo MediaPipe Face Detection
        self.detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.6
        )
        
        # 2. Khởi tạo OpenVINO Inference Engine
        core = ov.Core()
        model = core.read_model(model_path)
        self.compiled_model = core.compile_model(model, "CPU")
        self.output_layer = self.compiled_model.output(0)

    def extract_vector(self, face_crop):
        # Chuẩn hóa ảnh cho Model Intel (128x128 pixel)
        face_resized = cv2.resize(face_crop, (128, 128))
        # Định dạng Intel yêu cầu: [1, 3, 128, 128]
        input_blob = np.expand_dims(face_resized.transpose(2, 0, 1), axis=0)
        
        # Chạy nhận diện lấy vector (256 chiều đối với model 0095)
        vector = self.compiled_model([input_blob])[self.output_layer]
        return vector.flatten().astype('float32')

    def detect_faces(self, frame):
        results = self.detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_data = []
        if results.detections:
            h, w, _ = frame.shape
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                x, y, bw, bh = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)
                face_img = frame[max(0,y):y+bh, max(0,x):x+bw]
                if face_img.size > 0:
                    face_data.append((face_img, (x, y, bw, bh)))
        return face_data
