import cv2
import mediapipe as mp
import mediapipe.python.solutions.face_mesh as mpFaceMesh
import mediapipe.python.solutions.drawing_utils as mpDraw
import time

################################
wCam, hCam = 640, 480
################################


mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils


#for capture video
# cap = cv2.VideoCapture(1) #Here In my laptop cam 1 is working
# cap.set(3, wCam)
# cap.set(4, hCam)
pTime = 0


# faceMesh = mpFaceMesh.FaceMesh(max_num_faces=4)
# drawSpec = mpDraw.DrawingSpec(thickness=1, circle_radius=1)

# while True:
#     success, img = cap.read()
#     imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     results = faceMesh.process(imgRGB)
#     if results.multi_face_landmarks:
#         for faceLms in results.multi_face_landmarks:
#             mpDraw.draw_landmarks(img, faceLms, mpFaceMesh.FACE_CONNECTIONS, drawSpec)
    
#     #fps
#     cTime = time.time()
#     fps = 1 / (cTime - pTime)
#     pTime = cTime
#     cv2.putText(img, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX,
#                 1, (255, 0, 0), 3)


#     #display
#     cv2.imshow('cap', img)
#     if cv2.waitKey(1) == 113:
#         break









cap = cv2.VideoCapture(1)
cap.set(3, wCam)
cap.set(4, hCam)


with mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5) as face_detection:
  while cap.isOpened():
    success, image = cap.read()
    if not success:
      print("Ignoring empty camera frame.")
      # If loading a video, use 'break' instead of 'continue'.
      continue

    # To improve performance, optionally mark the image as not writeable to
    # pass by reference.
    image.flags.writeable = False
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image)

    # Draw the face detection annotations on the image.
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if results.detections:
      for detection in results.detections:
        mp_drawing.draw_detection(image, detection)
    # Flip the image horizontally for a selfie-view display.
    cv2.imshow('MediaPipe Face Detection', cv2.flip(image, 1))
    if cv2.waitKey(5) & 0xFF == 27:
      break
  
  
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(image, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX,
                1, (255, 0, 0), 3)



cap.release()