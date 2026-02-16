import cv2

img = cv2.imread("images/image3.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

img = cv2.resize(img, (600, 600))

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("Grayscale shape:", gray.shape)

print("Resized:", img.shape)

_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(
    thresh,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)

    cv2.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

cv2.imshow("Threshold", thresh)
cv2.imshow("Detected", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
