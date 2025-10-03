import os
import numpy as np
import cv2
from random import randint

# Create the 'images' directory if it doesn't exist
os.makedirs('images', exist_ok=True)

# Function to generate an image with random circles
def generate_image_with_circles(image_size=(128, 128)):
    # Create a blank grayscale image
    image = np.zeros(image_size, dtype=np.uint8)

    # Randomly determine the number of circles (between 30 and 50)
    num_circles = randint(30, 50)

    # Draw random circles
    for _ in range(num_circles):
        # Random center and radius
        center = (randint(0, image_size[0]), randint(0, image_size[1]))
        radius = randint(5, min(image_size) // 4)

        # Random color (grayscale)
        color = randint(50, 255)

        # Draw the circle
        cv2.circle(image, center, radius, color, -1)

    return image, num_circles

# Generate 100 images
for i in range(100):
    image, num_circles = generate_image_with_circles()
    filename = f"images/image_{i+1}_circles_{num_circles}.png"
    cv2.imwrite(filename, image)
