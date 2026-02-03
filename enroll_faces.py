import os
import faiss
import json
import numpy as np
import cv2
from face_engine import FaceEngine

MODEL_XML = "intel/face-reidentification-retail-0095/FP16/face-reidentification-retail-0095.xml"
engine = FaceEngine(MODEL_XML)

def start_enrollment():
    index = faiss.IndexFlatL2(256) # Model 0095 trả về vector 256 chiều
    metadata = []
    root = "data/known_faces"

    for name in os.listdir(root):
        person_path = os.path.join(root, name)
        if not os.path.isdir(person_path): continue
        
        for img_name in os.listdir(person_path):
            img = cv2.imread(os.path.join(person_path, img_name))
            faces = engine.detect_faces(img)
            if faces:
                vector = engine.extract_vector(faces[0][0])
                index.add(np.array([vector]))
                metadata.append(name)
                print(f"Đã học mặt: {name}")

    faiss.write_index(index, "storage/face_vectors.index")
    with open("storage/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)

if __name__ == "__main__":
    start_enrollment()
