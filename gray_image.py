import cv2

img = cv2.imread("images/input.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

print("Gray Shape:", gray.shape)

cv2.namedWindow("Original", cv2.WINDOW_AUTOSIZE)

cv2.imshow("Original", img)
cv2.imshow("Grayscale", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()
