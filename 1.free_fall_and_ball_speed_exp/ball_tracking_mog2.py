import cv2
import numpy as np
import time
from collections import deque

BALL_DIAMETER_CM = 4.0
TRAIL_LENGTH = 64
FPS_SMOOTHING = 10
MIN_AREA = 300

trail = deque(maxlen=TRAIL_LENGTH)
timestamps = deque(maxlen=FPS_SMOOTHING)
positions = deque(maxlen=FPS_SMOOTHING)
px_per_cm = None

bg_sub = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)


def detect_ball(frame):
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    fg_mask = bg_sub.apply(blurred)

    _, mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_AREA:
        return None, mask

    ((cx, cy), radius) = cv2.minEnclosingCircle(c)

    if radius < 10:
        return None, mask

    return (int(cx), int(cy), int(radius)), mask


def compute_speed(px_per_cm_val):
    if len(positions) < 2 or px_per_cm_val is None or px_per_cm_val == 0:
        return 0.0, 0.0, 0.0

    dx_px = positions[-1][0] - positions[-2][0]
    dy_px = positions[-1][1] - positions[-2][1]
    dist_px = np.hypot(dx_px, dy_px)

    dt = timestamps[-1] - timestamps[-2]
    if dt == 0:
        return 0.0, 0.0, 0.0

    speed_px = dist_px / dt
    speed_cm = speed_px / px_per_cm_val
    speed_ms = speed_cm / 100.0

    return speed_cm, speed_ms, speed_px


def draw_overlay(frame, detection, speed_cm, speed_ms):
    if detection is not None:
        cx, cy, r = detection

        top_left = (cx - r, cy - r)
        bottom_right = (cx + r, cy + r)
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)

        cv2.drawMarker(frame, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 1)

        label = f"Ball ({cx},{cy})"
        cv2.putText(frame, label, (cx - r, cy - r - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    for i in range(1, len(trail)):
        if trail[i - 1] is None or trail[i] is None:
            continue
        thickness = int(np.sqrt(TRAIL_LENGTH / float(i + 1)) * 2)
        cv2.line(frame, trail[i - 1], trail[i], (0, 140, 255), thickness)

    hud_y = 30

    def put(text):
        nonlocal hud_y
        cv2.putText(frame, text, (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        hud_y += 28

    put(f"Speed: {speed_cm:.1f} cm/s  |  {speed_ms:.2f} m/s")
    put("Press 'q' to quit  |  'm' toggle mask view")

    return frame


def main():
    global px_per_cm

    cap = cv2.VideoCapture("videoplayback.mp4")
    if not cap.isOpened():
        print("[ERROR] Cannot open video.")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("output_tracked.mp4", fourcc, fps, (w, h))

    show_mask = False

    print("--------------------------------------")
    print(" Ball Tracker  |  MOG2 Background Sub")
    print(" Known diameter: 4 cm")
    print(" Keys: q = quit, m = toggle mask view")
    print("--------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()

        detection, mask = detect_ball(frame)

        if detection is not None:
            cx, cy, r = detection
            trail.append((cx, cy))
            positions.append((cx, cy))
            timestamps.append(now)

            diameter_px = r * 2
            px_per_cm = diameter_px / BALL_DIAMETER_CM
        else:
            trail.append(None)

        speed_cm, speed_ms, _ = compute_speed(px_per_cm)

        frame = draw_overlay(frame, detection, speed_cm, speed_ms)

        out.write(frame)
        cv2.imshow("Ball Tracker", frame)

        if show_mask:
            cv2.imshow("FG Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("FG Mask")

    cap.release()
    out.release()
    print("Output saved to output_tracked.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()