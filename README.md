# omni-angle-face

**omni-angle-face** is a high-performance, real-time Python application built on **OpenCV** and **`face_recognition`**. It detects and identifies a specific target face—even when rotated at 90°, 180°, or 270° angles—and overlays a green bounding box around only the recognized individual.

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![License](https://img.shields.io/badge/license-MIT-brightgreen.svg)

## Features

- **Omni-Angle Detection:** Detects faces oriented sideways (90°/270°) or upside-down (180°) by dynamically analyzing rotated frame perspectives.
- **Persistent Encoding Storage:** Captures and saves 128-d face embeddings into a local `pickle` file on initial setup, bypassing re-registration on subsequent runs.
- **High-FPS Optimization:** Downscales frame resolution during processing and skips alternate frames to deliver smooth, low-latency video streaming.
- **Targeted Filtering:** Specifically highlights the target identity with a labeled green bounding box while filtering out unrecognized faces.

## Requirements

*Note: C++ Build Tools or `cmake` is required for installing `dlib`.*

- Python 3.8+
- OpenCV (`opencv-python`)
- `face_recognition`
- `pickle` (Standard Library)

## Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/MohsenRahbar/omni-angle-face.git](https://github.com/MohsenRahbar/omni-angle-face.git)
   cd omni-angle-face

```

2. **Install dependencies:**
```bash
pip install opencv-python face_recognition numpy

```



## Usage

1. **Launch the application:**
```bash
python main.py

```


2. **First-Time Registration:**
* Face the camera and press **`SPACE`** to capture your face profile.
* The extracted embedding vector is automatically saved to `mohsen_face.pkl`.


3. **Real-Time Recognition:**
* The live webcam feed launches immediately on future runs.
* Rotate your face or camera—**omni-angle-face** re-maps spatial coordinates back to the original orientation and draws a green bounding box labeled **"Mohsen"**.
* Press **`q`** to quit.


4. **Resetting Profile Data:**
* Delete `mohsen_face.pkl` from the root directory to prompt re-registration on the next launch.



## Architecture & Optimization

1. **Deep Learning Embeddings:** Generates 128-dimensional face representations using `face_recognition`.
2. **Coordinate Re-Mapping:** Calculates inverse transformations (`map_box_to_original`) for rotated detections back to native resolution coordinates.
3. **Performance Scaling:** Downsamples video frames to 25% resolution during inference and scales bounding coordinates back up by a factor of 4, keeping CPU overhead minimal.

## Project Structure

```text
omni-angle-face/
├── main.py              # Main execution script
├── mohsen_face.pkl      # Saved face embeddings (generated on first run)
├── LICENSE              # Project license
└── README.md            # Documentation

```

## License

This project is licensed under the terms of the [LICENSE](https://www.google.com/search?q=LICENSE) file included in the repository.
