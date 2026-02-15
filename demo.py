import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load image
img = cv2.imread('satellite.png', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (512, 512))

block_size = 64
reconstructed = np.zeros_like(img)

# Simple reconstruction kernel
kernel = np.eye(block_size)

# Divide & Conquer (block-wise processing)
for i in range(0, 512, block_size):
    for j in range(0, 512, block_size):
        block = img[i:i+block_size, j:j+block_size]
        reconstructed[i:i+block_size, j:j+block_size] = block @ kernel

# Display
plt.figure(figsize=(5,5))
plt.imshow(reconstructed, cmap='gray')
plt.title("Block-wise Reconstructed Image")
plt.axis('off')
plt.show()
