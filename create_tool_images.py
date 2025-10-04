from PIL import Image
import random

# Load background (table) and tool images
background = Image.open("assets/table.jpg")
tool1 = Image.open("tool1.png")
tool2 = Image.open("tool2.png")

# Randomly place tools on the table
for i in range(1000):
    composite = background.copy()
    x = random.randint(0, background.width - tool1.width)
    y = random.randint(0, background.height - tool1.height)
    composite.paste(tool1, (x, y), tool1)
    composite.save(f"tool_image_{i}.jpg")

