import cv2
import numpy as np
import os
from random import randint
from tqdm import tqdm

def is_overlapping(existing_circles, center, radius):
    for (existing_center, existing_radius) in existing_circles:
        distance = np.sqrt((center[0] - existing_center[0])**2 + (center[1] - existing_center[1])**2)
        if distance < (radius + existing_radius):
            return True
    return False

def generate_image_with_non_overlapping_circles(image_size=(128, 128)):
    target_sum = int(image_size[0] * image_size[1] * 225 * 0.4)
    image = np.zeros(image_size, dtype=np.uint8)
    existing_circles = []
    num_circles = randint(5, 50)
    for _ in range(num_circles):
        attempts = 0
        while attempts < 100:  # Limit attempts to avoid infinite loops
            center = (randint(0, image_size[0]), randint(0, image_size[1]))
            radius = randint(5, min(image_size) // 6)
            if not is_overlapping(existing_circles, center, radius):
                existing_circles.append((center, radius))
                color = randint(50, 255)
                cv2.circle(image, center, radius, color, -1)
                break
            attempts += 1
    current_sum = np.sum(image)
    assert current_sum > 0
    image = image * (target_sum / current_sum)
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)
    return image, len(existing_circles)

if __name__ == "__main__":
    os.makedirs('images', exist_ok=True)
    print("Creating images...")
    for i in tqdm(range(100_000)):
        image, num_circles = generate_image_with_non_overlapping_circles()
        filename = f"images/image_{i+1}_circles_{num_circles}.png"
        cv2.imwrite(filename, image)
