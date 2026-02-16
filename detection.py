import cv2


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

image_path = "images/image4.jpg" 
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found!")
else:
    
    img = cv2.resize(img, (700, 700))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.05, 
        minNeighbors=6, 
        minSize=(50, 50)
    )
    
    face_count = len(faces)
    print(f"File: {image_path} | Faces detected: {face_count}")

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

       
    cv2.putText(img, f"Faces Found: {face_count}", (30, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Universal Detector", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()