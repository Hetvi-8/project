import cv2

# Load face cascade file 
face_cascade = cv2.CascadeClassifier( "haarcascade_frontalface_default.xml" )

# Read image 
img = cv2.imread("images/image5.jpg")

# Resize to 600x600 
img = cv2.resize(img, (600, 600))

# Convert to grayscale 
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces - stricter parameters to avoid false positives
faces = face_cascade.detectMultiScale( gray, scaleFactor=1.1, minNeighbors=7, minSize=(50, 50) )

# Count faces 
face_count = len(faces)
print("=" * 40)
print(f"Total Faces Found: {face_count}")
print("=" * 40)

# Draw rectangle on faces 
for (x, y, w, h) in faces: 
    cv2.rectangle( 
        img, (x, y), 
        (x + w, y + h), 
        (0, 255, 0), 
        2 )

# Display face count on image
cv2.putText(img, f"Faces: {face_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

# Show image 
cv2.imshow("Face Detection", img) 
cv2.waitKey(0) 
cv2.destroyAllWindows()
