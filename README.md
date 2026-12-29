# Computer Vision OCR

![Computer Vision OCR preview](https://i.imgur.com/x1uceba.png)

A Python webcam script that runs real-time OCR with OpenCV and Tesseract and shows a side-by-side threshold preview.

## What it does
- Captures live webcam frames, converts to grayscale, and applies an inverse binary threshold.
- Extracts words above a confidence threshold (`60`) with `pytesseract`, drawing green bounding boxes and labels on the original feed.
- Displays a live timestamp, exit prompt, and a side-by-side original + threshold view (`q` to quit).

## How to run
Install `opencv-python`, `pytesseract`, and `numpy`, install Tesseract OCR (`brew install tesseract` on macOS), then run:

```bash
python3 ocr_webcam.py
