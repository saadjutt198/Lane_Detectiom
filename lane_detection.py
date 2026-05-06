import cv2
import numpy as np
import sys

# ═══════════════════════════════════════════════════════
#  PIPELINE FUNCTIONS
# ═══════════════════════════════════════════════════════

def load_image(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image

def to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def apply_blur(gray_image):
    return cv2.GaussianBlur(gray_image, (5, 5), 0)

def apply_canny(blurred_image):
    # Lower thresholds handle sunset/low-contrast roads
    return cv2.Canny(blurred_image, 30, 100)

def region_of_interest(image):
    height, width = image.shape[:2]
    triangle = np.array([[
        (0,          int(height * 0.95)),   # bottom-left  (avoids car hood)
        (width,      int(height * 0.95)),   # bottom-right (avoids car hood)
        (width // 2, int(height * 0.55))    # top-center   (horizon)
    ]], dtype=np.int32)
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, triangle, 255)
    return cv2.bitwise_and(image, mask)

def apply_hough(roi_edges):
    return cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=30,
        minLineLength=30,
        maxLineGap=200
    )

def average_lines(image, lines):
    """
    Separate left/right by BOTH slope AND position.
    Left lane:  negative slope + center x on LEFT half
    Right lane: positive slope + center x on RIGHT half
    """
    left_lines  = []
    right_lines = []

    if lines is None:
        return None, None

    width = image.shape[1]

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope     = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        # Filter nearly horizontal lines (noise)
        if abs(slope) < 0.4:
            continue

        # Use center x of line segment to confirm left/right side
        mid_x = (x1 + x2) / 2

        if slope < 0 and mid_x < width / 2:
            left_lines.append((slope, intercept))
        elif slope > 0 and mid_x > width / 2:
            right_lines.append((slope, intercept))

    left_avg  = np.mean(left_lines,  axis=0) if left_lines  else None
    right_avg = np.mean(right_lines, axis=0) if right_lines else None
    return left_avg, right_avg

def make_line_coords(image, line_params):
    if line_params is None:
        return None
    height = image.shape[0]
    slope, intercept = line_params
    y1 = int(height * 0.95)   # stops above car hood
    y2 = int(height * 0.55)   # matches ROI top
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return (x1, y1, x2, y2)

def draw_lanes(image, left_coords, right_coords):
    line_image = np.zeros_like(image)
    if left_coords is not None:
        cv2.line(line_image,
                 (left_coords[0],  left_coords[1]),
                 (left_coords[2],  left_coords[3]), (0, 255, 0), 8)
    if right_coords is not None:
        cv2.line(line_image,
                 (right_coords[0], right_coords[1]),
                 (right_coords[2], right_coords[3]), (0, 255, 0), 8)
    return cv2.addWeighted(image, 0.8, line_image, 1.0, 0)

def run_pipeline(frame):
    try:
        # ── Resize to 1280x720 — handles 4K and any resolution ──
        frame = cv2.resize(frame, (1280, 720))

        gray         = to_grayscale(frame)
        blurred      = apply_blur(gray)
        edges        = apply_canny(blurred)
        roi          = region_of_interest(edges)
        lines        = apply_hough(roi)
        left_avg, right_avg = average_lines(frame, lines)
        left_coords         = make_line_coords(frame, left_avg)
        right_coords        = make_line_coords(frame, right_avg)
        result              = draw_lanes(frame, left_coords, right_coords)
        return result
    except Exception as e:
        print(f"Pipeline warning: {e}")
        return frame

# ═══════════════════════════════════════════════════════
#  INPUT MODE 1 — Single Image
# ═══════════════════════════════════════════════════════

def process_image(path):
    print(f"[IMAGE] Processing: {path}")
    image  = load_image(path)
    result = run_pipeline(image)
    cv2.imshow("Lane Detection — Image", result)
    print("Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ═══════════════════════════════════════════════════════
#  INPUT MODE 2 — Video File
# ═══════════════════════════════════════════════════════

def process_video(path):
    print(f"[VIDEO] Processing: {path}")
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print(f"Error: Could not open video: {path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Output is always 1280x720 after resize
    out = cv2.VideoWriter(
        "output_video.avi",
        cv2.VideoWriter_fourcc(*"XVID"),
        fps, (1280, 720)
    )

    print("Press Q to quit.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video finished.")
            break

        result = run_pipeline(frame)
        frame_count += 1

        cv2.putText(result, f"FPS: {fps}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Lane Detection — Video", result)
        out.write(result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Done! {frame_count} frames processed.")
    print("Output saved to: output_video.avi")

# ═══════════════════════════════════════════════════════
#  INPUT MODE 3 — Live Webcam
# ═══════════════════════════════════════════════════════

def process_webcam():
    print("[WEBCAM] Starting live lane detection...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error reading from webcam.")
            break

        result = run_pipeline(frame)

        cv2.putText(result, "LIVE", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Lane Detection — Live", result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def print_usage():
    print("""
╔══════════════════════════════════════════════╗
║        Lane Detection System                 ║
║        Python + OpenCV                       ║
╠══════════════════════════════════════════════╣
║  Usage:                                      ║
║    python lane_detection.py image  <file>    ║
║    python lane_detection.py video  <file>    ║
║    python lane_detection.py webcam           ║
║                                              ║
║  Examples:                                   ║
║    python lane_detection.py image  road.jpg  ║
║    python lane_detection.py video  drive.mp4 ║
║    python lane_detection.py webcam           ║
╚══════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)

    mode = sys.argv[1].lower()

    if mode == "image":
        if len(sys.argv) < 3:
            print("Please provide image path.")
        else:
            process_image(sys.argv[2])

    elif mode == "video":
        if len(sys.argv) < 3:
            print("Please provide video path.")
        else:
            process_video(sys.argv[2])

    elif mode == "webcam":
        process_webcam()

    else:
        print(f"Unknown mode: '{mode}'")
        print_usage()