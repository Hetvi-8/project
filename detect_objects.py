import cv2

# Read image
img = cv2.imread("images/image3.jpg")

# Check if image loaded properly
if img is None:
    print("Error: Image not found!")
    exit()

# Resize image to 600x600
img = cv2.resize(img, (600, 600))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Print resized shape
print("Resized:", img.shape)

# Apply threshold
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

# Find contours
contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Draw bounding boxes
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

# Show results
cv2.imshow("Threshold", thresh)
cv2.imshow("Detected", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
