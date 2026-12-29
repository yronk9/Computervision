import os
import re
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np
import pytesseract

OCR_EVERY_N_FRAMES = 5
CONFIDENCE_THRESHOLD = 60.0
WORD_PATTERN = re.compile(r"^[A-Za-z]+$")


def configure_tesseract() -> None:
    """Use an explicit path only if needed; macOS Homebrew installs are usually on PATH."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.exists(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return

    for candidate in ("tesseract", "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        resolved = shutil.which(candidate) if "/" not in candidate else (candidate if os.path.exists(candidate) else None)
        if resolved:
            pytesseract.pytesseract.tesseract_cmd = resolved
            return


def open_camera() -> cv2.VideoCapture:
    """Open the default camera using AVFoundation on macOS, with a standard fallback."""
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()

    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        return cap

    cap.release()
    raise RuntimeError("Error: Could not open camera. Check macOS Camera permissions.")


def parse_confidence(raw_conf) -> float:
    try:
        return float(raw_conf)
    except (TypeError, ValueError):
        return -1.0


def detect_words(thresh: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
    data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT)
    detections = []

    for i, raw_text in enumerate(data.get("text", [])):
        conf = parse_confidence(data["conf"][i])
        if conf <= CONFIDENCE_THRESHOLD:
            continue

        word = raw_text.strip()
        if WORD_PATTERN.fullmatch(word):
            box = (
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["width"][i]),
                int(data["height"][i]),
            )
            detections.append((word, box))

    return detections


def main() -> int:
    configure_tesseract()

    try:
        cap = open_camera()
    except RuntimeError as exc:
        print(exc)
        return 1

    frame_count = 0
    last_detections: list[tuple[str, tuple[int, int, int, int]]] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Error: Could not read frame.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

            if frame_count % OCR_EVERY_N_FRAMES == 0:
                try:
                    last_detections = detect_words(thresh)
                except pytesseract.TesseractNotFoundError:
                    print("Error: Tesseract not found. Install it with: brew install tesseract")
                    return 1

            for word, (x, y, w, h) in last_detections:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label_y = y - 10 if y - 10 > 20 else y + h + 20
                cv2.putText(frame, word, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"Time: {current_time}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to exit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            thresh_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
            if thresh_bgr.shape[:2] != frame.shape[:2]:
                thresh_bgr = cv2.resize(thresh_bgr, (frame.shape[1], frame.shape[0]))

            combined_frame = np.hstack((frame, thresh_bgr))
            cv2.imshow("Original and Preprocessed Frames", combined_frame)

            frame_count += 1
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
