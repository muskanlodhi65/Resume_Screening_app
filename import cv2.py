import cv2

# Open camera
cam = cv2.VideoCapture(0)

# Get width and height
width = cam.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cam.get(cv2.CAP_PROP_FRAME_HEIGHT)

# Calculate megapixels
megapixels = (width * height) / 1_000_000

print(f"Camera Resolution: {int(width)} x {int(height)}")
print(f"Megapixels: {megapixels:.2f} MP")

cam.release()
