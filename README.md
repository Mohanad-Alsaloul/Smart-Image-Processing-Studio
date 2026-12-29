
# Smart Image Processing Studio

A desktop application for digital image processing and analysis,
developed using Python and PySide6.

The application provides an interactive graphical interface for
applying image processing algorithms, comparing original and
processed images, visualizing histograms, and evaluating results.

## Features

- Interactive graphical user interface.
- Side-by-side original and processed image comparison.
- Grayscale and RGB histogram visualization.
- Adjustable algorithm parameters.
- Multiple input source options.
- Image saving and CSV export.
- Sample images and automated tests.

## Implemented Modules

| Module | Description |
|---|---|
| 1. Image Representation | Grayscale conversion, RGB conversion, channel extraction |
| 2. Image Enhancement | Log transformation, contrast stretching, histogram equalization |
| 3. Filtering & Restoration | Gaussian noise, salt-and-pepper noise, mean, median, Gaussian, Laplacian, and Wiener filtering |
| 5. Edge Detection | Roberts, Prewitt, Sobel, Laplacian, and Canny |
| 6. Segmentation | Global thresholding, Otsu, and adaptive thresholding |
| 8. Feature Analysis | Intensity statistics, connected components, area, perimeter, and bounding boxes |
| 9. Color Processing | RGB/HSI conversion, color slicing, hue segmentation, smoothing, and sharpening |
| 10. JPEG Compression | Quality comparison, compression ratios, MSE, and PSNR |

## Technologies

- Python
- PySide6
- NumPy
- Pillow
- Matplotlib

## Installation

Clone the repository:

```bash
git clone https://github.com/Mohanad-Alsaloul/Smart-Image-Processing-Studio.git
cd Smart-Image-Processing-Studio
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Install the required libraries:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the application:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Project Structure

```text
Smart-Image-Processing-Studio/
├── main.py
├── requirements.txt
├── image_studio/
├── examples/
├── tests/
├── README_AR.md
└── README.md
```

## Testing

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Sample Images

Sample images are available in the `examples` directory for
testing image enhancement, edge detection, segmentation,
and color processing.

## Documentation

Arabic documentation is available in [README_AR.md](README_AR.md).

## Author

Mohanad Al-Saloul

Computer Systems Engineering

Digital Image Processing — Final Practical Project
