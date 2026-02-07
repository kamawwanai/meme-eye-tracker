# Meme Eye Tracker System

A real-time eye tracking application that monitors your gaze direction and displays a warning video when you look away from the screen for too long 

## Features

- **Real-time eye tracking** using MediaPipe Face Landmarker
- **Calibration system** for personalized gaze detection
- **Custom warning video** - choose any video to play when distracted
- **Audio alerts** via VLC player

## Demo

Will be later...

## Requirements

- Python 3.8+
- Webcam
- VLC Media Player (for audio playback)

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/kamawwanai/meme-eye-tracker.git
cd meme-eye-tracker
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Download MediaPipe model
Download `face_landmarker.task` from [MediaPipe](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models) and place it in the project root directory.

Direct link: [face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)

### 4. Install VLC Media Player
- **Windows**: Download from [https://www.videolan.org/vlc/](https://www.videolan.org/vlc/)
- **Linux**: `sudo apt install vlc`
- **macOS**: `brew install --cask vlc`

## Usage

### 1. Run the application
```bash
python main.py
```

### 2. Choose warning video
Click the **"Choose Warning Video"** button and select a video file (MP4, AVI, MOV, MKV, FLV, WMV).

### 3. Start calibration
Click **"Start Calibration"** and look straight at the camera for 3 seconds (90 frames).

### 4. Start working
Once calibrated, the system will monitor your gaze. If you look away for more than 2.5 seconds, the warning video will appear.

## Configuration

You can adjust these parameters in the code:

```python
# Calibration duration (frames)
CALIBRATION_FRAMES = 90  # ~3 seconds at 30 FPS

# Gaze direction thresholds (0.0 - 1.0)
UP_THRESHOLD = 0.43
DOWN_THRESHOLD = 0.53
LEFT_THRESHOLD = 0.35
RIGHT_THRESHOLD = 0.65

# Distraction warning delay (seconds)
DISTRACTION_TIME_THRESHOLD = 2.5
```

## How It Works

1. **Face Detection**: Uses MediaPipe Face Landmarker to detect 478 facial landmarks
2. **Iris Tracking**: Tracks iris position (landmarks 468, 473) relative to eye boundaries
3. **Calibration**: Collects baseline iris position when looking straight
4. **Direction Detection**: Compares current iris position to calibration baseline
5. **Warning Trigger**: Displays video + audio when distraction exceeds threshold

## Troubleshooting

### Audio not playing
- Ensure VLC is installed and in PATH
- Check console for "Audio started via VLC" message
- Try running VLC manually to verify installation

### Camera not detected
- Check camera permissions
- Ensure no other application is using the camera
- Try changing camera index in code: `cv2.VideoCapture(0)` → `cv2.VideoCapture(1)`

### Face landmarks not detected
- Ensure good lighting conditions
- Position your face clearly in front of the camera
- Check that `face_landmarker.task` is in the correct location