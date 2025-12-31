import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

baseOptions = python.BaseOptions(model_asset_path='./blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(base_options=baseOptions, min_detection_confidence=0.5)


img_path = './data/testImg.png'
img = cv2.imread(img_path)
# img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# H, W, _ = img.shape

with vision.FaceDetector.create_from_options(options) as face_detection:
    mp_img = mp.Image.create_from_file(img_path)
    out = face_detection.detect(mp_img)

    if out.detections is not None:
        for detection in out.detections:
            box = detection.bounding_box
            x, y, w, h = box.origin_x, box.origin_y, box.width, box.height
            
            # draw a rectangle around the face(s)
            #img = cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 10)

            # blur faces
            img[y:y + h, x:x + w, :] = cv2.blur(img[y:y + h, x:x + w, :], (30, 30))


    cv2.imshow('img', img)
    cv2.waitKey(0)

    
