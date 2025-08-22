# Cam-Gesture-Control

Control a camera with hand gestures:
- ✋ Open hand = Take photo
- ✌️ Peace sign = Create collage

## Setup
1. Connect Raspberry Pi Camera
2. Run:
```bash
sudo apt install python3-picamera2 python3-opencv
python3 photo_booth.py

### Usage
- Stand 2-3 Feet from camera
- Show gesture for 1 second
- Press 'q' to quit.
- Photos will be saved to /photo_booth/

#### Dependancies
- requirements.txt
