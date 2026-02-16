import cv2

# Read image
img = cv2.imread("images/input.jpg")

# Check if image loaded
if img is None:
    print("❌ Image not found!")
else:
    print("✅ Image Loaded Successfully")
    print("Image Shape:", img.shape)

    cv2.imshow("Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()