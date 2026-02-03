import cv2
import faiss
import json
import numpy as np
from camera import RTSPStream # Sử dụng class RTSP đã viết ở các bước trước
from face_engine import FaceEngine

# Cấu hình
RTSP_URL = "rtsp://admin:Mlah2026@@192.168.0.110:37777/path" 
THRESHOLD = 0.5 # Khoảng cách nhỏ hơn 0.5 là người quen
MODEL_XML = "intel/face-reidentification-retail-0095/FP16/face-reidentification-retail-0095.xml"

# Tải dữ liệu đã học
index = faiss.read_index("storage/face_vectors.index")
with open("storage/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

engine = FaceEngine(MODEL_XML)
cam = RTSPStream(RTSP_URL).start()

while True:
    frame = cam.frame.copy() if cam.frame is not None else None
    if frame is None: continue

    faces = engine.detect_faces(frame)
    for face_img, (x, y, w, h) in faces:
        vector = engine.extract_vector(face_img)
        dist, idx = index.search(np.array([vector]), 1)
        
        if dist[0][0] < THRESHOLD:
            name = metadata[idx[0][0]]
            color = (0, 255, 0)
        else:
            name = "NGUOI LA!"
            color = (0, 0, 255)
            # Bạn có thể thêm lệnh gửi thông báo Telegram ở đây

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("He thong An ninh", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cam.stop()
cv2.destroyAllWindows()





