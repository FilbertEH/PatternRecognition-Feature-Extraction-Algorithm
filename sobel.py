import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import filters

kx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]])
ky = np.array([[1, 2, 1],
               [0, 0, 0],
               [-1, -2, -1]])


def convolve(img, k):
    padded = np.pad(img.astype(float), 1, mode="reflect")
    h, w = img.shape
    out = np.zeros((h, w))
    for i in range(3):
        for j in range(3):
            out += k[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel(img):
    gx = convolve(img, kx)
    gy = convolve(img, ky)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)


def to_uint8(a):
    return np.clip(np.abs(a), 0, 255).astype(np.uint8)


path = sys.argv[1] if len(sys.argv) > 1 else "images/placeholder_astronaut.jpg"
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

gx, gy, mag = sobel(gray)

cv_gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
cv_gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
cv_mag = cv2.magnitude(cv_gx, cv_gy)

sk_mag = filters.sobel(gray.astype(float)) * 4 * np.sqrt(2)

print("Gx diff:", np.abs(gx - cv_gx).max())
print("Gy diff:", np.abs(gy - cv_gy).max())
print("Gy diff (abs):", np.abs(np.abs(gy) - np.abs(cv_gy)).max())
print("magnitude diff vs OpenCV:", np.abs(mag - cv_mag).max())
d = np.abs(mag - sk_mag)
print("magnitude diff vs skimage (inside):", d[1:-1, 1:-1].max())
print("magnitude diff vs skimage (border):", d.max())

titles = ["Original", "Ours", "OpenCV", "scikit-image"]
images = [gray, to_uint8(mag), to_uint8(cv_mag), to_uint8(sk_mag)]
plt.figure(figsize=(16, 4))
for n, (t, im) in enumerate(zip(titles, images)):
    plt.subplot(1, 4, n + 1)
    plt.imshow(im, cmap="gray")
    plt.title(t)
    plt.axis("off")
plt.tight_layout()
plt.savefig("results/comparison.png", dpi=120)
