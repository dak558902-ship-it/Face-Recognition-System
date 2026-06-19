import os
import sys
import argparse
import glob
import cv2

# Create LBPH recognizer with compatibility across OpenCV versions
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except Exception:
    try:
        recognizer = cv2.createLBPHFaceRecognizer()
    except Exception:
        print("LBPHFaceRecognizer not available. Install opencv-contrib-python.")
        sys.exit(1)

trainer_path = os.path.join("trainer", "trainer.yml")
if os.path.exists(trainer_path):
    recognizer.read(trainer_path)
else:
    print(f"Trainer file not found: {trainer_path}")
    sys.exit(1)

names = {0: "Deepak"}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

parser = argparse.ArgumentParser(description="Run face recognition from camera or image")
parser.add_argument("--camera", "-c", type=int, help="camera index to try first")
parser.add_argument("--image", "-i", help="path to an image file to run recognition on instead of camera")
args = parser.parse_args()

cam = None
frame = None
if args.image:
    if not os.path.isfile(args.image):
        print(f"Image not found: {args.image}")
        sys.exit(1)
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Failed to read image: {args.image}")
        sys.exit(1)
else:
    # try provided camera index first, then try indices 0..4
    indices = [args.camera] if args.camera is not None else []
    indices += [i for i in range(0, 5) if args.camera is None or i != args.camera]
    for idx in indices:
        try:
            cam = cv2.VideoCapture(idx)
            if cam is not None and cam.isOpened():
                print(f"Opened camera index: {idx}")
                break
            else:
                if cam is not None:
                    cam.release()
        except Exception:
            cam = None

    if cam is None or not cam.isOpened():
        print("Cannot open any camera. You can pass --image <path> to run on a single image.")
        sys.exit(1)

while True:
    ret, frame = cam.read()
    if not ret or frame is None:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        try:
            id_, confidence = recognizer.predict(gray[y:y + h, x:x + w])
        except Exception:
            id_, confidence = -1, 100.0

        if confidence < 70:
            name = names.get(id_, "Unknown")
        else:
            name = "Unknown"

        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Face Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()