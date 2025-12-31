import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

baseOptions = python.BaseOptions(model_asset_path='./blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(base_options=baseOptions, min_detection_confidence=0.5)


img_path = './data/testImg.png'
img = cv2.imread(img_path)
# img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

with vision.FaceDetector.create_from_options(options) as face_detection:
    mp_img = mp.Image.create_from_file(img_path)
    out = face_detection.detect(mp_img)

    print(out.detections)
