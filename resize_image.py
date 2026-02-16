import cv2

img = cv2.imread("images/input.jpg")

resize = cv2.resize(img, (300, 300))

print("Original:", img.shape)
print("Resized :", resize.shape)

cv2.imshow("Original", img)
cv2.imshow("Resized", resize)

cv2.waitKey(0)
cv2.destroyAllWindows()
