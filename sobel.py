import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from skimage import filters

kx = np.array([[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]])
ky = np.array([[1, 2, 1],
               [0, 0, 0],
               [-1, -2, -1]])


def apply_kernel(img, k):
    padded = np.pad(img.astype(float), 1, mode="reflect")
    h, w = img.shape
    out = np.zeros((h, w))
    for i in range(3):
        for j in range(3):
            out += k[i, j] * padded[i:i + h, j:j + w]
    return out


def sobel(img):
    gx = apply_kernel(img, kx)
    gy = apply_kernel(img, ky)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)


def to_uint8(a):
    top = np.percentile(a, 99)
    return (255 * np.clip(a / top, 0, 1)).astype(np.uint8)


path = sys.argv[1] if len(sys.argv) > 1 else "images/my_photo.jpg"
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

gx, gy, mag = sobel(gray)

cv_gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
cv_gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
cv_mag = cv2.magnitude(cv_gx, cv_gy)

scale = 4 * np.sqrt(2)
sk_default = filters.sobel(gray.astype(float)) * scale
sk_mirror = filters.sobel(gray.astype(float), mode="mirror") * scale

print("image size:", gray.shape[1], "x", gray.shape[0])
print("Gx diff vs OpenCV:", np.abs(gx - cv_gx).max())
print("Gy diff vs OpenCV:", np.abs(gy - cv_gy).max())
print("Gy diff vs OpenCV (abs):", np.abs(np.abs(gy) - np.abs(cv_gy)).max())
print("magnitude diff vs OpenCV:", np.abs(mag - cv_mag).max())
print("magnitude diff vs skimage default:", np.abs(mag - sk_default).max())
print("magnitude diff vs skimage default (inside):", np.abs(mag - sk_default)[1:-1, 1:-1].max())
print("magnitude diff vs skimage mirror:", np.abs(mag - sk_mirror).max())
print("max magnitude:", mag.max())
print("pixels above 255:", round(100 * (mag > 255).mean(), 1), "%")

blurred = gaussian_filter(gray.astype(float), sigma=1.5)
_, _, mag_blur = sobel(blurred)
binary = (mag_blur > 0.2 * mag_blur.max()).astype(np.uint8) * 255

cv2.imwrite("results/gray.png", gray)
cv2.imwrite("results/sobel_ours.png", to_uint8(mag))
cv2.imwrite("results/sobel_opencv.png", to_uint8(cv_mag))
cv2.imwrite("results/sobel_skimage.png", to_uint8(sk_default))
cv2.imwrite("results/sobel_gx.png", to_uint8(np.abs(gx)))
cv2.imwrite("results/sobel_gy.png", to_uint8(np.abs(gy)))
cv2.imwrite("results/sobel_blur.png", to_uint8(mag_blur))
cv2.imwrite("results/sobel_blur_threshold.png", binary)

titles = ["Original (gray)", "Ours", "OpenCV", "scikit-image"]
images = [gray, to_uint8(mag), to_uint8(cv_mag), to_uint8(sk_default)]
plt.figure(figsize=(16, 4))
for n, (t, im) in enumerate(zip(titles, images)):
    plt.subplot(1, 4, n + 1)
    plt.imshow(im, cmap="gray")
    plt.title(t)
    plt.axis("off")
plt.tight_layout()
plt.savefig("results/comparison.png", dpi=120)
