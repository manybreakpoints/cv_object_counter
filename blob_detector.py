import cv2
import numpy as np

# Load your 128x128 grayscale image
image = cv2.imread('your_image.png', cv2.IMREAD_GRAYSCALE)

# Set up the detector with default parameters
params = cv2.SimpleBlobDetector_Params()

# Filter by color (since it's grayscale, we only need to set the minimum/maximum intensity)
params.filterByColor = True
params.blobColor = 255  # Detect bright blobs

# Filter by area (optional)
params.filterByArea = True
params.minArea = 10
params.maxArea = 1000

# Filter by circularity (optional)
params.filterByCircularity = False

# Filter by convexity (optional)
params.filterByConvexity = False

# Filter by inertia (optional)
params.filterByInertia = False

# Create a detector with the parameters
detector = cv2.SimpleBlobDetector_create(params)

# Detect blobs
keypoints = detector.detect(image)

# Draw detected blobs as red circles
blank = np.zeros((1, 1))
blobs = cv2.drawKeypoints(image, keypoints, blank, (0, 0, 255),
                          cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

# Show the result
cv2.imshow("Blobs", blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()

