import cv2

# Read image
img = cv2.imread("images/image7.jpg")

# Resize
img = cv2.resize(img, (600, 600))

# Convert to gray
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Blur
blur = cv2.GaussianBlur(gray, (7, 7), 0)

# Threshold
_, thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)

# Find contours
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

count = 0

for cnt in contours:

    area = cv2.contourArea(cnt)

    if area > 500:   # Ignore small noise
        count += 1

        x, y, w, h = cv2.boundingRect(cnt)

        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)

# Show count
cv2.putText(img, f"Objects: {count}", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0,0,255), 2)

print("Total Objects:", count)

cv2.imshow("Object Counting", img)
cv2.imshow("Threshold", thresh)

cv2.waitKey(0)
cv2.destroyAllWindows()
