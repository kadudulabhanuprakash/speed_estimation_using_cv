import cv2
import numpy as np
import os
import sys

# ──────────────────────────────────────────────
# Globals for mouse callback
# ──────────────────────────────────────────────
ref_points = []          # [(x1,y1), (x2,y2)]
selecting = True


def mouse_cb(event, x, y, flags, param):
    global ref_points, selecting
    if event == cv2.EVENT_LBUTTONDOWN and len(ref_points) < 2:
        ref_points.append((x, y))
        print(f"  Point {len(ref_points)} marked at x={x}, y={y}")
        if len(ref_points) == 2:
            selecting = False


def main():
    global ref_points, selecting

    # ── 1. Load video ────────────────────────────
    video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bike.mp4")
    print(f"Loading: {video_path}")

    if not os.path.isfile(video_path):
        print(f"Error: file not found: {video_path}"); return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: cannot open video."); return

    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps:.2f}")

    # ── 2. Show first frame and let user mark two vertical reference lines ──
    ret, first_frame = cap.read()
    if not ret:
        print("Error: cannot read first frame."); return

    # Resize for display if too large
    h, w = first_frame.shape[:2]
    scale = 1.0
    if w > 1280:
        scale = 1280 / w
        first_frame = cv2.resize(first_frame, (int(w * scale), int(h * scale)))

    print("\n=== Mark TWO reference points (left click) on the first frame ===")
    print("    These define two vertical lines the bike will cross.")
    cv2.namedWindow("Mark Reference Points")
    cv2.setMouseCallback("Mark Reference Points", mouse_cb)

    while selecting:
        display = first_frame.copy()
        for i, pt in enumerate(ref_points):
            cv2.line(display, (pt[0], 0), (pt[0], display.shape[0]), (0, 255, 0), 2)
            cv2.putText(display, f"P{i+1}", (pt[0]+5, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Mark Reference Points", display)
        if cv2.waitKey(30) & 0xFF == 27:   # ESC to abort
            print("Aborted."); return

    cv2.destroyWindow("Mark Reference Points")

    # Sort points left-to-right by x
    ref_points.sort(key=lambda p: p[0])
    line1_x = ref_points[0][0]
    line2_x = ref_points[1][0]

    # Undo display scaling to get real pixel coords
    line1_x = int(line1_x / scale)
    line2_x = int(line2_x / scale)

    dist_input = input("Enter known real-world distance between the two points (meters) [default=3.0]: ").strip()
    known_dist = float(dist_input) if dist_input else 3.0
    print(f"Using distance: {known_dist} m")
    pixel_dist = abs(line2_x - line1_x)
    print(f"Pixel distance between lines: {pixel_dist} px")
    print(f"Scale: {known_dist / pixel_dist:.4f} m/px")

    # ── 3. Background subtraction setup ──────────
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind

    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=50, detectShadows=True
    )

    # Morphological kernels
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    # ── Video writers for saving output ────────────
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_track = cv2.VideoWriter("bike_tracking_output.mp4", fourcc, fps, (w, h))
    out_mask  = cv2.VideoWriter("bike_fg_mask_output.mp4", fourcc, fps, (w, h))

    # ── 4. Tracking state ────────────────────────
    cross_time_1 = None     # frame number when bike centroid crosses line1
    cross_time_2 = None     # frame number when bike centroid crosses line2
    prev_cx = None           # previous centroid x of tracked object
    frame_no = 0
    speed_found = False

    print("\nProcessing... (press 'q' to quit early)\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1

        # Apply background subtraction
        fg_mask = bg_sub.apply(frame)

        # Remove shadows (shadow pixels = 127 in MOG2)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Pick the LARGEST contour (highest area → the bike, not background people)
        best = None
        best_area = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500:          # ignore tiny noise
                continue
            if area > best_area:
                best_area = area
                best = cnt

        display = frame.copy()

        # Draw reference lines
        cv2.line(display, (line1_x, 0), (line1_x, h), (0, 255, 0), 2)
        cv2.line(display, (line2_x, 0), (line2_x, h), (0, 255, 0), 2)
        frame_display_full = display  # keep full-res copy for saving

        if best is not None:
            x, y, bw, bh = cv2.boundingRect(best)
            cx = x + bw // 2
            cy = y + bh // 2

            # Draw bounding box and centroid
            cv2.rectangle(display, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            cv2.circle(display, (cx, cy), 5, (255, 0, 0), -1)

            # Check crossing of line 1 (first reference)
            if cross_time_1 is None:
                if x <= line1_x <= x + bw:
                    cross_time_1 = frame_no
                    print(f">> Bike crossed LINE 1 at frame {frame_no}")
                elif prev_cx is not None:
                    if (prev_cx <= line1_x <= cx) or (cx <= line1_x <= prev_cx):
                        cross_time_1 = frame_no
                        print(f">> Bike crossed LINE 1 at frame {frame_no}")

            # Check crossing of line 2
            if cross_time_2 is None:
                if x <= line2_x <= x + bw:
                    cross_time_2 = frame_no
                    print(f">> Bike crossed LINE 2 at frame {frame_no}")
                elif prev_cx is not None:
                    if (prev_cx <= line2_x <= cx) or (cx <= line2_x <= prev_cx):
                        cross_time_2 = frame_no
                        print(f">> Bike crossed LINE 2 at frame {frame_no}")

            prev_cx = cx

        # Show speed once both lines are crossed
        if cross_time_1 is not None and cross_time_2 is not None and not speed_found:
            dt_frames = abs(cross_time_2 - cross_time_1)
            dt_seconds = dt_frames / fps
            speed_mps = known_dist / dt_seconds
            speed_kmph = speed_mps * 3.6
            print(f"\n{'='*45}")
            print(f"  Frames between crossings : {dt_frames}")
            print(f"  Time                     : {dt_seconds:.3f} s")
            print(f"  Speed                    : {speed_mps:.2f} m/s")
            print(f"  Speed                    : {speed_kmph:.2f} km/h")
            print(f"{'='*45}\n")
            speed_found = True

        if speed_found:
            cv2.putText(display, f"Speed: {speed_kmph:.1f} km/h",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            frame_display_full = display.copy()  # update with speed text

        # Resize for display
        if w > 1280:
            display = cv2.resize(display, (int(w * scale), int(h * scale)))
            fg_show = cv2.resize(fg_mask, (int(w * scale), int(h * scale)))
        else:
            fg_show = fg_mask

        # Save full-resolution frames to output files
        out_track.write(frame_display_full)
        mask_bgr = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        out_mask.write(mask_bgr)

        cv2.imshow("Tracking", display)
        cv2.imshow("Foreground Mask", fg_show)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    if not speed_found:
        print("Bike did not cross both reference lines in the video.")

    cap.release()
    out_track.release()
    out_mask.release()
    print("Saved: bike_tracking_output.mp4")
    print("Saved: bike_fg_mask_output.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

