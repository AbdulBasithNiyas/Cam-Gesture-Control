# photo_booth_mac.py
import os
import time
import cv2
import numpy as np

from typing import Any
cv2: Any

# ---------- Output folder ----------
OUT_DIR = "photo_booth"
os.makedirs(OUT_DIR, exist_ok=True)  # no sudo on macOS

# ---------- OpenCV webcam ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No webcam available. Plug in a camera and try again.")
# Try to set resolution (may be ignored by some drivers)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("[info] Using OpenCV webcam (macOS/USB camera).")


def read_frame_bgr():
    """Return a BGR frame from webcam."""
    ok, frame = cap.read()
    if not ok:
        return False, None
    return True, frame  # already BGR


# ---------- Gesture detection ----------
GESTURE_HOLD_TIME = 1.0  # seconds to hold gesture

last_detection_time = 0.0
gesture_detected = False
photo_count = 0
photos = []  # used for collage sequence


def detect_hand(frame_bgr):
    """Very simple skin-color based hand detection + rough finger count."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Basic skin range (tweak if needed for lighting/skin tones)
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([30, 200, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # Clean up mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, 0

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 3000:
        return False, 0

    # Convexity defects for finger counting
    if len(largest) < 3:
        return True, 1  # blob found but can't count; assume 1

    hull_idx = cv2.convexHull(largest, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3:
        return True, 1

    defects = cv2.convexityDefects(largest, hull_idx)
    if defects is None:
        return True, 1

    finger_count = 0
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        if d > 10000:  # threshold for finger separation
            finger_count += 1

    return True, finger_count + 1  # add thumb


print("Photo Booth Ready!")
print("✋ Open hand (≥4 fingers) → Take photo")
print("✌️ Peace sign (≤3 fingers) → Create collage (3 frames)")

try:
    while True:
        ok, frame_bgr = read_frame_bgr()
        if not ok:
            print("[warn] Failed to read frame.")
            continue

        hand_found, finger_count = detect_hand(frame_bgr)
        current_time = time.time()

        if hand_found:
            # Overlay finger count
            cv2.putText(frame_bgr, f"Fingers: {finger_count}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if not gesture_detected:
                gesture_detected = True
                last_detection_time = current_time
                photo_count = 0
                photos = []
            else:
                time_left = GESTURE_HOLD_TIME - \
                    (current_time - last_detection_time)
                if time_left > 0:
                    cv2.putText(frame_bgr, f"Hold gesture: {time_left:.1f}s",
                                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 255), 2)
                else:
                    # ---- Open hand → single photo ----
                    if finger_count >= 4:
                        timestamp = time.strftime("%Y%m%d-%H%M%S")
                        filename = os.path.join(
                            OUT_DIR, f"photo_{timestamp}.jpg")
                        cv2.imwrite(filename, frame_bgr)
                        print(f"[saved] {os.path.abspath(filename)}")
                        cv2.imshow("Preview", frame_bgr)
                        cv2.waitKey(800)
                        gesture_detected = False
                        photos = []

                    # ---- Peace sign → 3-shot collage ----
                    else:  # finger_count <= 3
                        if photo_count < 3:
                            photos.append(frame_bgr.copy())
                            photo_count += 1
                            last_detection_time = current_time
                            cv2.putText(frame_bgr, f"Captured {photo_count}/3", (20, 140),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                        if photo_count == 3:
                            # Build 2x2 grid: [0,1; 2, gray(0)]
                            h, w = photos[0].shape[:2]
                            top_row = np.hstack([photos[0], photos[1]])
                            gray0 = cv2.cvtColor(photos[0], cv2.COLOR_BGR2GRAY)
                            gray0 = cv2.cvtColor(gray0, cv2.COLOR_GRAY2BGR)
                            bottom_row = np.hstack([photos[2], gray0])
                            collage = np.vstack([top_row, bottom_row])

                            timestamp = time.strftime("%Y%m%d-%H%M%S")
                            filename = os.path.join(
                                OUT_DIR, f"collage_{timestamp}.jpg")
                            cv2.imwrite(filename, collage)
                            print(f"[saved] {os.path.abspath(filename)}")
                            cv2.imshow("Collage", collage)
                            cv2.waitKey(1200)
                            gesture_detected = False
                            photos = []
        else:
            gesture_detected = False
            photos = []
            photo_count = 0

        cv2.imshow("Photo Booth", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
