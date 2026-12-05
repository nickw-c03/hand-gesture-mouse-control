"""
Hand Gesture Control PRO v3
--------------------------------
INDEX FINGER              -> move mouse cursor (calibrated + smoothed)
THUMB + MIDDLE FINGER     -> pinch together = click / drag
                             (index finger stays free just for pointing)
FIST                      -> pause / resume tracking
PEACE SIGN                -> scroll mode (move hand up/down)
THUMBS UP / DOWN          -> volume up / down
OPEN PALM + swipe         -> Previous / Next (arrow keys)
TWO HANDS, both pinching
  (thumb+middle), move
  hands apart / together  -> zoom in / out, with a visual stretch line

KEYBOARD (camera window focused):
  q -> quit
  p -> manually pause/resume
  c -> calibrate cursor range (do this first!)
  h -> show/hide the on-screen legend

Setup:
    pip install opencv-python mediapipe pyautogui

CALIBRATION:
    Press 'c', then for 4 seconds move your index finger around a
    comfortable range in front of the camera. Maps your natural hand
    range to the full screen.

Run:
    python hand_gesture_control.py
"""

import os
import time
import math
import urllib.request

import cv2
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ============================== CONFIG ==============================
CAM_INDEX = 0

ONE_EURO_MIN_CUTOFF = 0.8
ONE_EURO_BETA = 0.4

CLICK_PINCH_THRESHOLD = 40   # thumb-to-middle-finger distance (px) that counts as a click pinch
SWIPE_THRESHOLD = 120
SWIPE_COOLDOWN = 1.0
FIST_COOLDOWN = 1.2
VOLUME_REPEAT_DELAY = 0.25
SCROLL_SENSITIVITY = 15
ZOOM_SENSITIVITY = 0.06

CALIBRATION_SECONDS = 4
CAL_X_MIN, CAL_X_MAX = 0.15, 0.85
CAL_Y_MIN, CAL_Y_MAX = 0.15, 0.85

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
# ======================================================================

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
screen_w, screen_h = pyautogui.size()


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand tracking model (first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_landmark_px(lm, idx, w, h):
    return (int(lm[idx].x * w), int(lm[idx].y * h))


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def filter(self, x, t):
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = max(t - self.t_prev, 1e-6)
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (x - self.x_prev) / dt
        dx_smooth = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_smooth)
        a = self._alpha(cutoff, dt)
        x_smooth = a * x + (1 - a) * self.x_prev
        self.x_prev = x_smooth
        self.dx_prev = dx_smooth
        self.t_prev = t
        return x_smooth


def fingers_extended(lm, w, h):
    pts = {i: get_landmark_px(lm, i, w, h) for i in range(21)}
    index = pts[8][1] < pts[6][1]
    middle = pts[12][1] < pts[10][1]
    ring = pts[16][1] < pts[14][1]
    pinky = pts[20][1] < pts[18][1]
    thumb = distance(pts[4], pts[0]) > distance(pts[3], pts[0]) * 1.05
    return [thumb, index, middle, ring, pinky]


def classify_gesture(flags):
    thumb, index, middle, ring, pinky = flags
    if not any(flags):
        return "FIST"
    if index and middle and not ring and not pinky:
        return "PEACE"
    if thumb and not index and not middle and not ring and not pinky:
        return "THUMB"
    if all(flags):
        return "OPEN_PALM"
    return "OTHER"


def draw_hud(frame, mode_text, gesture_text, fps, show_help, calibrating, cal_time_left):
    h, w, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (320, 100), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    cv2.putText(frame, f"Mode: {mode_text}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Gesture: {gesture_text}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Press 'h' for help, 'c' to calibrate", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if calibrating:
        msg = f"CALIBRATING: move finger around comfortable range! ({cal_time_left:.1f}s)"
        cv2.rectangle(frame, (0, h // 2 - 30), (w, h // 2 + 30), (0, 0, 150), -1)
        cv2.putText(frame, msg, (10, h // 2 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if show_help:
        legend = [
            "INDEX FINGER          -> move cursor",
            "THUMB + MIDDLE pinch  -> click / drag",
            "FIST                  -> pause / resume",
            "PEACE SIGN            -> scroll (move hand up/down)",
            "THUMBS UP/DOWN        -> volume up/down",
            "OPEN PALM + swipe     -> prev / next",
            "BOTH HANDS pinch+move -> zoom in/out",
            "q = quit  p = pause  c = calibrate  h = toggle help",
        ]
        panel_h = 30 + len(legend) * 25
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - panel_h - 20), (560, h - 20), (0, 0, 0), -1)
        frame[:] = cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0)
        for i, line in enumerate(legend):
            cv2.putText(frame, line, (10, h - panel_h + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_zoom_line(frame, p1, p2, zooming_in):
    color = (0, 255, 0) if zooming_in else (0, 0, 255)
    cv2.line(frame, p1, p2, color, 3)
    cv2.circle(frame, p1, 10, color, -1)
    cv2.circle(frame, p2, 10, color, -1)
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 20)
    label = "ZOOMING IN" if zooming_in else "ZOOMING OUT"
    cv2.putText(frame, label, mid, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def main():
    ensure_model()

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    filter_x = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)
    filter_y = OneEuroFilter(ONE_EURO_MIN_CUTOFF, ONE_EURO_BETA)

    is_dragging = False
    paused = False
    show_help = True

    last_swipe_time = 0
    last_fist_time = 0
    last_volume_time = 0
    wrist_history = []
    prev_scroll_y = None
    prev_zoom_dist = None

    cal_x_min, cal_x_max = CAL_X_MIN, CAL_X_MAX
    cal_y_min, cal_y_max = CAL_Y_MIN, CAL_Y_MAX
    calibrating = False
    cal_end_time = 0
    cal_seen_x = []
    cal_seen_y = []

    frame_ts = 0
    prev_time = time.time()
    fps = 0

    print("Hand Gesture Control PRO v3 running.")
    print("Press 'c' first to calibrate your comfortable hand range.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        frame_ts += 33
        result = landmarker.detect_for_video(mp_image, frame_ts)

        gesture_text = "-"
        mode_text = "PAUSED" if paused else "TRACKING"
        cal_time_left = max(cal_end_time - time.time(), 0) if calibrating else 0

        hands_lm = result.hand_landmarks if result.hand_landmarks else []

        # Draw landmark dots for whichever hands are visible
        for hlm in hands_lm:
            for point_idx in [4, 8, 12, 16, 20, 0]:
                p = get_landmark_px(hlm, point_idx, w, h)
                cv2.circle(frame, p, 6, (0, 255, 0), -1)

        # ==================== TWO-HAND ZOOM (highest priority when active) ====================
        zoom_active = False
        if len(hands_lm) == 2 and not paused and not calibrating:
            lm_a, lm_b = hands_lm[0], hands_lm[1]
            thumb_a, middle_a = get_landmark_px(lm_a, 4, w, h), get_landmark_px(lm_a, 12, w, h)
            thumb_b, middle_b = get_landmark_px(lm_b, 4, w, h), get_landmark_px(lm_b, 12, w, h)

            pinching_a = distance(thumb_a, middle_a) < CLICK_PINCH_THRESHOLD
            pinching_b = distance(thumb_b, middle_b) < CLICK_PINCH_THRESHOLD

            if pinching_a and pinching_b:
                zoom_active = True
                anchor_a = get_landmark_px(lm_a, 0, w, h)  # wrist
                anchor_b = get_landmark_px(lm_b, 0, w, h)
                hands_dist = distance(anchor_a, anchor_b)

                zooming_in = True
                if prev_zoom_dist is not None:
                    delta = hands_dist - prev_zoom_dist
                    zooming_in = delta >= 0
                    if abs(delta) > 4:
                        pyautogui.keyDown('ctrl')
                        pyautogui.scroll(int(delta * ZOOM_SENSITIVITY * 10))
                        pyautogui.keyUp('ctrl')
                prev_zoom_dist = hands_dist

                draw_zoom_line(frame, anchor_a, anchor_b, zooming_in)
                gesture_text = "ZOOMING IN" if zooming_in else "ZOOMING OUT"

        if not zoom_active:
            prev_zoom_dist = None

        # ==================== SINGLE-HAND GESTURES (skip while zooming) ====================
        if hands_lm and not paused and not zoom_active:
            lm = hands_lm[0]
            flags = fingers_extended(lm, w, h)
            gesture = classify_gesture(flags)

            index_tip = get_landmark_px(lm, 8, w, h)
            thumb_tip = get_landmark_px(lm, 4, w, h)
            middle_tip = get_landmark_px(lm, 12, w, h)
            wrist = get_landmark_px(lm, 0, w, h)
            now = time.time()

            norm_ix = lm[8].x
            norm_iy = lm[8].y

            # Click-pinch overrides misclassification (e.g. looks like PEACE)
            click_pinch = distance(thumb_tip, middle_tip) < CLICK_PINCH_THRESHOLD
            if click_pinch and flags[1]:  # index still extended = intentional point+click
                gesture = "CLICK"

            gesture_text = gesture

            # ---------------- Calibration capture ----------------
            if calibrating:
                cal_seen_x.append(norm_ix)
                cal_seen_y.append(norm_iy)

            # ---------------- FIST: pause/resume ----------------
            if gesture == "FIST" and now - last_fist_time > FIST_COOLDOWN:
                paused = True
                last_fist_time = now
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False

            # ---------------- PEACE: scroll mode ----------------
            elif gesture == "PEACE":
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                if prev_scroll_y is not None:
                    delta = prev_scroll_y - wrist[1]
                    if abs(delta) > 2:
                        pyautogui.scroll(int(delta * SCROLL_SENSITIVITY / 10))
                prev_scroll_y = wrist[1]

            # ---------------- THUMB: volume ----------------
            elif gesture == "THUMB":
                prev_scroll_y = None
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                if now - last_volume_time > VOLUME_REPEAT_DELAY:
                    if thumb_tip[1] < wrist[1] - 40:
                        pyautogui.press('volumeup')
                        gesture_text = "THUMBS UP (vol+)"
                    elif thumb_tip[1] > wrist[1] + 10:
                        pyautogui.press('volumedown')
                        gesture_text = "THUMBS DOWN (vol-)"
                    last_volume_time = now

            # ---------------- CLICK or normal pointing/swipe ----------------
            elif not calibrating:
                prev_scroll_y = None

                # Cursor movement (calibrated + one-euro smoothed)
                norm_x = (norm_ix - cal_x_min) / max(cal_x_max - cal_x_min, 1e-6)
                norm_y = (norm_iy - cal_y_min) / max(cal_y_max - cal_y_min, 1e-6)
                norm_x = min(max(norm_x, 0.0), 1.0)
                norm_y = min(max(norm_y, 0.0), 1.0)
                target_x = norm_x * screen_w
                target_y = norm_y * screen_h

                t = time.time()
                smooth_x = filter_x.filter(target_x, t)
                smooth_y = filter_y.filter(target_y, t)
                pyautogui.moveTo(smooth_x, smooth_y)

                if gesture == "CLICK":
                    if not is_dragging:
                        pyautogui.mouseDown()
                        is_dragging = True
                    gesture_text = "CLICK (thumb+middle)"
                    cv2.line(frame, thumb_tip, middle_tip, (0, 255, 0), 3)
                else:
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False

                if gesture == "OPEN_PALM":
                    wrist_history.append(wrist[0])
                    if len(wrist_history) > 10:
                        wrist_history.pop(0)
                    if len(wrist_history) == 10 and now - last_swipe_time > SWIPE_COOLDOWN:
                        movement = wrist_history[-1] - wrist_history[0]
                        if movement > SWIPE_THRESHOLD:
                            pyautogui.press('right')
                            gesture_text = "SWIPE RIGHT"
                            last_swipe_time = now
                            wrist_history.clear()
                        elif movement < -SWIPE_THRESHOLD:
                            pyautogui.press('left')
                            gesture_text = "SWIPE LEFT"
                            last_swipe_time = now
                            wrist_history.clear()
                else:
                    wrist_history.clear()

            if calibrating and time.time() >= cal_end_time:
                calibrating = False
                if len(cal_seen_x) > 10:
                    cal_x_min, cal_x_max = min(cal_seen_x), max(cal_seen_x)
                    cal_y_min, cal_y_max = min(cal_seen_y), max(cal_seen_y)
                    print(f"Calibration complete. X:[{cal_x_min:.2f},{cal_x_max:.2f}] "
                          f"Y:[{cal_y_min:.2f},{cal_y_max:.2f}]")
                else:
                    print("Calibration had too little data, keeping previous range.")

        elif not hands_lm:
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            wrist_history.clear()
            prev_scroll_y = None

            if paused:
                pass  # need a hand to un-pause via fist; nothing to do with no hand

        if paused and hands_lm and not zoom_active:
            lm = hands_lm[0]
            flags = fingers_extended(lm, w, h)
            gesture = classify_gesture(flags)
            now = time.time()
            if gesture == "FIST" and now - last_fist_time > FIST_COOLDOWN:
                paused = False
                last_fist_time = now

        now_t = time.time()
        fps = 1 / max(now_t - prev_time, 1e-6)
        prev_time = now_t

        draw_hud(frame, mode_text, gesture_text, fps, show_help, calibrating, cal_time_left)
        cv2.imshow("Hand Gesture Control PRO v3 (press q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
        elif key == ord('h'):
            show_help = not show_help
        elif key == ord('c'):
            calibrating = True
            cal_end_time = time.time() + CALIBRATION_SECONDS
            cal_seen_x = []
            cal_seen_y = []
            print("Calibrating... move your index finger around a comfortable range now.")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
