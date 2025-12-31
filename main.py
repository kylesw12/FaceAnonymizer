import argparse
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def processImage(img, mp_img, face_detection):
    out = face_detection.detect(mp_img)

    if out.detections is not None:
        for detection in out.detections:
            box = detection.bounding_box
            x, y, w, h = box.origin_x, box.origin_y, box.width, box.height
            
            # draw a rectangle around the face(s)
            #img = cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 10)

            # blur faces
            img[y:y + h, x:x + w, :] = cv2.blur(img[y:y + h, x:x + w, :], (80, 80))
    return img

args = argparse.ArgumentParser()

args.add_argument("--mode", default='image')
args.add_argument("--filePath", default='./data/testImg.png')
args = args.parse_args()

baseOptions = python.BaseOptions(model_asset_path='./blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(base_options=baseOptions, min_detection_confidence=0.5)

# img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# H, W, _ = img.shape

with vision.FaceDetector.create_from_options(options) as face_detection:
    if args.mode in ["image"]:
        #read image
        img = cv2.imread(args.filePath)
        mp_img = mp.Image.create_from_file(args.filePath)
        img = processImage(img, mp_img, face_detection)
        cv2.imshow("output", img)
        cv2.waitKey(0)
    
    elif args.mode in ['video']:

        cap = cv2.VideoCapture(args.filePath)
        ret, frame = cap.read()
        while ret:
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame = processImage(frame, mp_frame, face_detection)
            cv2.imshow("output", frame)
            ret, frame = cap.read()
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
        cap.release()
        cv2.destroyAllWindows()

    elif args.mode in ['webcam']:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        while True:
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            frame = processImage(frame, mp_frame, face_detection)
            cv2.imshow("output", frame)
            ret, frame = cap.read()
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()





    
