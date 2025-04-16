import cv2
import mediapipe as mp
import mediapipe.python.solutions.hands as Hands
import mediapipe.python.solutions.drawing_utils as mpDraw
import time

cap = cv2.VideoCapture(1)#Here In my laptop cam 1 is working

mpHands = Hands.Hands()

pTime = 0
cTime = 0

while (cap.isOpened()):
    success, img = cap.read()
    converted_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = mpHands.process(converted_image)
    
    if results.multi_hand_landmarks:
        for hands_in_frame in results.multi_hand_landmarks:
            for id, lm in enumerate(hands_in_frame.landmark):
               # print(id, lm)
                h, w, c = img.shape
                cx, cy = int(lm.x*w), int(lm.y*h)
                print(id, cx, cy)
                if id == 0:
                    cv2.circle(img, (cx, cy), 25, (255, 0, 255), cv2.FILLED)

            mpDraw.draw_landmarks(img, hands_in_frame, Hands.HAND_CONNECTIONS)

    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_COMPLEX, (2), (255,0,255), 3)

    cv2.imshow("hand tracking", img)
    if cv2.waitKey(1) == 113:
        break