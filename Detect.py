import cv2

modelpath = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
trainmodel = cv2.CascadeClassifier(modelpath)

camera = cv2.VideoCapture(0)

while True:
    status, image = camera.read()
    if not status:
        break

    faces = trainmodel.detectMultiScale(image, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 255), 4)

    cv2.imshow("Video", image)

    if cv2.waitKey(1) == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()