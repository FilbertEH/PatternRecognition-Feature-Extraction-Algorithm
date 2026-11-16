# Pattern Recognition Assignment: Edge Detection

Sobel Edge Detection: From Scratch vs. Library

## Task
Pick one algorithm from the lecture slides and implement it from scratch (basic modules such as
NumPy or SciPy are allowed). Take a picture with my own camera and process it with the
implementation. Do the same with an existing Python library (OpenCV, scikit-image, or similar),
then explain whether the two results are the same or different, and why.

## Chosen algorithm
Sobel operator, implemented with NumPy only and compared with `cv2.Sobel` (OpenCV) and
`skimage.filters.sobel` (scikit-image).

## How it works
1. Convert the photo to grayscale.
2. Pad the image by one pixel (reflect) so the output keeps the same size.
3. Slide the two 3x3 Sobel kernels over it to get Gx (vertical edges) and Gy (horizontal edges).
4. Combine them: `|G| = sqrt(Gx^2 + Gy^2)`.
5. Scale to 0-255 and save.

## Run it
```bash
pip install -r requirements.txt
python sobel_from_scratch.py images/my_photo.jpg
```

## Results
| Comparison | Result |
|---|---|
| Gx vs OpenCV | identical |
| Gy vs OpenCV | opposite sign (kernel convention), identical after abs |
| Magnitude vs OpenCV | identical |
| Magnitude vs scikit-image | identical after scaling by 4*sqrt(2); only the 1-pixel border differs because of padding (`mode="mirror"` fixes it) |

## Files
```
sobel_from_scratch.py   implementation + comparison
requirements.txt
images/my_photo.jpg     input photo
results/                comparison.png, sobel_manual.png, sobel_opencv.png, sobel_skimage.png, console_output.txt
```
