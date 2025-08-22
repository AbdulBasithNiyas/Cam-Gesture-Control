from picamera2 import Picamera2
import cv2
import numpy as np
import os
import time

from typing import Any
cv2: Any

# Create output directory
os.makedirs('photo_booth', exist_ok=True)
os.system('sudo chmod -R 777 photo_booth')
# Initialize camera
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"size": (640, 480)})
picam2.configure(config)
picam2.start()

# Gesture timing parameters
GESTURE_HOLD_TIME = 1.0  # Seconds to hold gesture
last_detection_time = 0
gesture_detected = False
photo_count = 0


def detect_hand(frame):
    """Skin-color based hand detection"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([30, 200, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 3000:
            hull = cv2.convexHull(largest, returnPoints=False)
            defects = cv2.convexityDefects(
                largest, hull) if hull is not None else None

            if defects is not None:
                finger_count = 0
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    if d > 10000:  # Depth threshold for finger separation
                        finger_count += 1
                return True, finger_count + 1  # Add 1 for thumb
    return False, 0


print("Photo Booth Ready!")
print("Show open hand (5 fingers) for single photo")
print("Show peace sign (2 fingers) for collage")

while True:
    frame = picam2.capture_array()
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Detect hand and count fingers
    hand_found, finger_count = detect_hand(frame_bgr)
    current_time = time.time()

    if hand_found:
        # Show finger count on screen
        cv2.putText(frame_bgr, f"Fingers: {finger_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if not gesture_detected:
            # New gesture detected
            gesture_detected = True
            last_detection_time = current_time
            photo_count = 0
        else:
            # Show countdown
            time_left = GESTURE_HOLD_TIME - \
                (current_time - last_detection_time)
            if time_left > 0:
                cv2.putText(frame_bgr, f"Hold gesture: {time_left:.1f}s", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            else:
                # Gesture held long enough - take photo(s)
                if finger_count >= 4:  # Open hand
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    filename = f"photo_booth/photo_{timestamp}.jpg"
                    cv2.imwrite(filename, frame_bgr)
                    print(f"Photo saved to: {os.path.abspath(filename)}")
                    cv2.imshow("Preview", frame_bgr)
                    cv2.waitKey(1000)
                    gesture_detected = False

                elif finger_count <= 3:  # Peace sign
                    if photo_count == 0:  # First of 3 photos
                        photos = [frame_bgr.copy()]
                        photo_count += 1
                        last_detection_time = current_time  # Reset timer
                    elif photo_count < 3:
                        photos.append(frame_bgr.copy())
                        photo_count += 1
                        last_detection_time = current_time
                    else:
                        # Create collage
                        timestamp = time.strftime("%Y%m%d-%H%M%S")
                        top_row = np.hstack(photos[:2])
                        bottom_row = np.hstack((photos[2], cv2.cvtColor(
                            cv2.cvtColor(photos[0], cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)))
                        collage = np.vstack((top_row, bottom_row))
                        filename = f"photo_booth/collage_{timestamp}.jpg"
                        cv2.imwrite(filename, collage)
                        print(f"Collage saved to: {os.path.abspath(filename)}")
                        cv2.imshow("Collage", collage)
                        cv2.waitKey(1500)
                        gesture_detected = False
    else:
        gesture_detected = False

    cv2.imshow("Photo Booth", frame_bgr)
    if cv2.waitKey(1) == ord('q'):
        break

picam2.stop()
cv2.destroyAllWindows()
