import cv2
import numpy as np

# -----------------------------
# INPUT / OUTPUT
# -----------------------------
input_video = r"C:\Users\kadud\Downloads\BALL_FALL.mp4"
output_video = "output_slow_with_g_stable.mp4"

# -----------------------------
# CONSTANTS & TUNING
# -----------------------------
BALL_DIAMETER_M = 0.5
SLOW_FACTOR = 5
MIN_CONTOUR_AREA = 800
G_THEORY = 9.81

# Stability parameters
MIN_FRAMES_FOR_DISPLAY = 5
MOVING_AVERAGE_WINDOW = 5

# -----------------------------
# VIDEO SETUP
# -----------------------------
cap = cv2.VideoCapture(input_video)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    output_video,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps / SLOW_FACTOR,
    (w, h)
)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Data storage
positions = []
times = []
pixel_heights = []
g_estimates = []
frame_id = 0

# -----------------------------
# HELPER FUNCTION
# -----------------------------
def estimate_gravity(positions, times, pixel_heights):
    """
    Estimate gravity using quadratic fit on ALL accumulated data.
    Uses median of ball heights for robust scale calibration.
    """
    if len(positions) < 3:
        return None

    # Robust scale: median of all measured ball heights
    pixel_diameter = np.median(pixel_heights)
    if pixel_diameter == 0:
        return None

    scale = BALL_DIAMETER_M / pixel_diameter

    # Convert to metres
    y_m = np.array(positions) * scale
    t_s = np.array(times)

    try:
        coeffs = np.polyfit(t_s, y_m, 2)
        g_est = abs(2 * coeffs[0])

        # Reject physically impossible values
        if g_est < 2.0 or g_est > 20.0:
            return None

        return g_est
    except:
        return None

# -----------------------------
# FRAME PROCESSING
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    # Pure brightness threshold -- no MOG2 needed for white-on-dark
    _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    g_current = None
    g_smoothed = None
    error_current = None

    if contours:
        cnt = max(contours, key=cv2.contourArea)

        if cv2.contourArea(cnt) > MIN_CONTOUR_AREA:
            x, y_pos, bw, bh = cv2.boundingRect(cnt)
            cy = y_pos + bh / 2

            positions.append(cy)
            times.append(frame_id / fps)
            pixel_heights.append(bh)

            cv2.rectangle(frame, (x, y_pos), (x + bw, y_pos + bh), (0, 255, 0), 2)

            # Centre marker
            cx = x + bw // 2
            cv2.drawMarker(frame, (cx, int(cy)), (0, 255, 255),
                           cv2.MARKER_CROSS, 12, 2)

            # ----- GRAVITY ESTIMATION -----
            g_current = estimate_gravity(positions, times, pixel_heights)

            if g_current is not None:
                g_estimates.append(g_current)

                # Moving average smoothing
                if len(g_estimates) >= MOVING_AVERAGE_WINDOW:
                    g_smoothed = np.mean(g_estimates[-MOVING_AVERAGE_WINDOW:])
                else:
                    g_smoothed = np.mean(g_estimates)

                error_current = abs((g_smoothed - G_THEORY) / G_THEORY) * 100

    # -----------------------------
    # OVERLAY
    # -----------------------------
    if g_smoothed is not None and len(positions) >= MIN_FRAMES_FOR_DISPLAY:
        cv2.putText(frame, f"Estimated g: {g_smoothed:.2f} m/s^2",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"Error: {error_current:.2f} %",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Expected g: {G_THEORY} m/s^2",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    elif len(positions) < MIN_FRAMES_FOR_DISPLAY:
        cv2.putText(frame, "Calibrating...",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    cv2.putText(frame, f"Frame: {frame_id}  |  Detections: {len(positions)}",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    out.write(frame)
    cv2.imshow("Free Fall - g Measurement", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_id += 1

cap.release()
out.release()
cv2.destroyAllWindows()

# -----------------------------
# FINAL RESULT
# -----------------------------
if g_estimates:
    final_g = np.mean(g_estimates[-20:])
    final_error = abs((final_g - G_THEORY) / G_THEORY) * 100
else:
    final_g = None
    final_error = None

print("\n" + "=" * 50)
print("           GRAVITY ESTIMATION RESULTS")
print("=" * 50)
if final_g is not None:
    print(f"  Estimated g:      {final_g:.3f} m/s^2")
    print(f"  Theoretical g:    {G_THEORY:.3f} m/s^2")
    print(f"  Error:            {final_error:.2f} %")
    print(f"  Total frames:     {frame_id}")
    print(f"  Data points used: {len(positions)}")
    print(f"  Scale: {np.median(pixel_heights):.0f} px = {BALL_DIAMETER_M} m")
else:
    print("  ERROR: Could not estimate gravity")
print("=" * 50)