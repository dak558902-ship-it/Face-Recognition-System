import cv2
import numpy as np
from PIL import Image
import os

dataset_path = "dataset"

try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except Exception:
    try:
        recognizer = cv2.createLBPHFaceRecognizer()
    except Exception:
        print("LBPHFaceRecognizer not available. Install opencv-contrib-python.")
        raise

face_samples = []
ids = []
label_ids = {}     # id -> name
name_to_id = {}    # name -> id
current_id = 0

# walk dataset recursively and collect image files
valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        _, ext = os.path.splitext(file)
        if ext.lower() not in valid_exts:
            continue

        image_path = os.path.join(root, file)

        # determine person name from parent directory name
        person_name = os.path.basename(root)
        if not person_name:
            continue

        if person_name not in name_to_id:
            name_to_id[person_name] = current_id
            label_ids[current_id] = person_name
            current_id += 1

        label_id = name_to_id[person_name]

        try:
            gray_img = Image.open(image_path).convert("L")
        except (PermissionError, OSError) as e:
            print(f"Skipping file {image_path}: {e}")
            continue

        image_array = np.array(gray_img, "uint8")
        face_samples.append(image_array)
        ids.append(label_id)

if len(face_samples) == 0:
    raise RuntimeError("No face samples found. Check dataset folder structure and file permissions.")

recognizer.train(face_samples, np.array(ids))

if not os.path.exists("trainer"):
    os.makedirs("trainer")

recognizer.save("trainer/trainer.yml")

print("Model Trained Successfully!")
print("Labels:", label_ids)