import cv2
import numpy as np
import numpy as np #numpy is used for numerical operations on arrays, often used in image processing

# Initialize the webcam
cap = cv2.VideoCapture(0)
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=True) # Create background subtractor object
#fgbg means foreground background
# varThreshold meaning sensitivity to motion, lower values = more sensitive
#history meaning number of frames to use for background modeling
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)# 0 at end - blur strength

    # Apply background subtraction
    fgmask = fgbg.apply(gray) #to get the foreground mask highlighting moving objects, minus the background from background
    #contours means the outlines of the moving objects
    contours, _ =cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # chain approx simple - averages out everything but mostly pixels

    for contour in contours:
        if cv2.contourArea(contour) < 500: #minimum area of contour to be considered motion
            continue
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2) #draw rectangle around moving object

    cv2.imshow('Motion Detection', frame)
    cv2.imshow('Foreground Mask', fgmask)

    if cv2.waitKey(1) & 0xFF == ord('q'): #press 'q' to exit
        break
    
# Initialize the webcam and face cascade
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40, detectShadows=True)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)

    # Apply background subtraction
    fgmask = fgbg.apply(gray)
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Detect motion
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)  # Blue for motion

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Green for faces

    cv2.imshow('Motion and Face Detection', frame)
    cv2.imshow('Foreground Mask', fgmask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
