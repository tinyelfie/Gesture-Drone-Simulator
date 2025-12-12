# gesture_drone_sim_opencv.py
# Pure OpenCV gesture-driven drone simulator
# Requirements: pip install opencv-python numpy

import cv2
import numpy as np
import math
import time
from collections import deque

# ------------------ CONFIG ------------------

CAM_W, CAM_H = 640, 480
SIM_W, SIM_H = 640, 480
TOTAL_W, TOTAL_H = CAM_W + SIM_W, CAM_H

DRONE_SPEED = 0.05        # units per frame
WORLD_RADIUS = 5.0        # how far drone can move from origin

GESTURE_STABLE_FRAMES = 5 # how many frames to confirm a gesture

# ------------------ DRONE STATE ------------------

drone_x = 0.0   # left/right
drone_z = 0.0   # forward/back (towards screen)
drone_state = "LANDED"

current_gesture = "NONE"
stable_gesture = "NONE"
gesture_history = deque(maxlen=GESTURE_STABLE_FRAMES)


# ------------------ UTIL: Skin Segmentation + Finger Counting ------------------

def skin_mask_from_bbox(img):
    """
    Compute a skin-colored mask for the frame.
    Uses YCrCb and HSV checks for robustness across skin tones.
    Returns mask (uint8) same size as img.
    """
    img_blur = cv2.GaussianBlur(img, (7, 7), 0)
    img_ycrcb = cv2.cvtColor(img_blur, cv2.COLOR_BGR2YCrCb)
    img_hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)

    # YCrCb skin range
    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(img_ycrcb, lower_ycrcb, upper_ycrcb)

    # HSV skin range (helps in some lighting)
    lower_hsv = np.array([0, 10, 60], dtype=np.uint8)
    upper_hsv = np.array([25, 150, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(img_hsv, lower_hsv, upper_hsv)

    # Combine and clean up
    mask = cv2.bitwise_or(mask_ycrcb, mask_hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)
    return mask


def find_largest_contour(mask):
    """Return the largest contour in mask or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # choose contour with largest area > small threshold
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if cv2.contourArea(contours[0]) < 1000:  # too small to be a hand
        return None
    return contours[0]


def count_fingers_by_defects(contour, drawing=None):
    """
    Count fingers using convexity defects method.
    Returns integer finger_count and optionally draws debug info onto drawing (BGR image).
    """
    if contour is None or len(contour) < 3:
        return 0

    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0

    # Convexity defects from index hull
    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return 0

    finger_count = 0
    h = 0
    for i in range(defects.shape[0]):
        s, e, f, depth = defects[i, 0]
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        # distances for angle calculation
        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)
        # apply cosine rule to find angle at defect point
        if b * c == 0:
            angle = 180.0
        else:
            cos_val = (b*b + c*c - a*a) / (2*b*c)
            cos_val = max(-1.0, min(1.0, cos_val))
            angle = math.degrees(math.acos(cos_val))

        # filter defects by angle and depth
        # depth is scaled by 256 in OpenCV
        if angle < 90 and depth > 10000:
            finger_count += 1
            if drawing is not None:
                cv2.circle(drawing, far, 5, (0, 255, 0), -1)
                cv2.line(drawing, start, far, (255, 0, 0), 1)
                cv2.line(drawing, end, far, (255, 0, 0), 1)

        # track deepest defect for heuristics
        if depth > h:
            h = depth

    # finger_count is number of defects between fingers; number of fingers is defects+1 usually
    # But limit to sensible range
    if finger_count <= 0:
        # Additional heuristic: if hull area is much larger than contour area -> maybe open palm
        if drawing is not None:
            pass
        return 0
    return min(5, finger_count + 1)


def estimate_finger_count_from_contour(contour, drawing=None):
    """
    Combines defect-count with area/ratio heuristics to estimate finger count robustly.
    Returns 0..5
    """
    if contour is None:
        return 0

    # bounding box & convex hull areas
    hull_pts = cv2.convexHull(contour)
    area_contour = cv2.contourArea(contour)
    area_hull = cv2.contourArea(hull_pts) if hull_pts is not None else 0

    if drawing is not None:
        cv2.drawContours(drawing, [contour], -1, (0, 128, 255), 2)
        if hull_pts is not None:
            cv2.drawContours(drawing, [hull_pts], -1, (0, 255, 0), 1)

    # if contour is very large and hull area ratio near 1 -> likely open palm
    if area_contour > 5000 and area_hull > 0:
        ratio = area_contour / area_hull
        if ratio > 0.75:
            return 5   # open palm

    # try convexity defects method
    defects_count = count_fingers_by_defects(contour, drawing)
    if defects_count > 0:
        return defects_count

    # fallback heuristics
    x, y, w, h = cv2.boundingRect(contour)
    aspect = w / (h + 1e-6)

    if aspect < 0.6 and area_contour > 4000:
        return 1

    if area_contour > 8000:
        return 5

    if area_contour > 4000:
        return 3

    return 0



# ------------------ GESTURE MAPPING & STABILIZER ------------------

def classify_gesture_from_count(finger_count):
    """
    Map a finger count to your gesture semantics.
    Mapping chosen to match original program:
      0 -> LAND (rock)
      5 (or 4+) -> HOVER (open palm)
      2 -> MOVE_FORWARD (scissors)
      1 -> MOVE_BACKWARD (index only)
      3 -> MOVE_LEFT (3 fingers)
    """
    if finger_count == 0:
        return "LAND"
    if finger_count >= 4:
        return "HOVER"
    if finger_count == 2:
        return "MOVE_FORWARD"
    if finger_count == 1:
        return "MOVE_BACKWARD"
    if finger_count == 3:
        return "MOVE_LEFT"
    return "NONE"


def update_stable_gesture(new_gesture):
    """Use history to smooth noisy gesture detection."""
    global stable_gesture
    gesture_history.append(new_gesture)
    if len(gesture_history) == GESTURE_STABLE_FRAMES:
        unique = set(gesture_history)
        if len(unique) == 1 and list(unique)[0] != "NONE":
            stable_gesture = list(unique)[0]


# ------------------ DRONE MOVEMENT (same as original) ------------------

def update_drone():
    """Move drone based on stable_gesture."""
    global drone_x, drone_z, drone_state

    if stable_gesture == "LAND":
        drone_state = "LANDED"
        drone_x *= 0.9
        drone_z *= 0.9
        return

    if stable_gesture == "HOVER":
        drone_state = "HOVERING"
        return

    drone_state = "FLYING"

    if stable_gesture == "MOVE_FORWARD":
        drone_z -= DRONE_SPEED
    elif stable_gesture == "MOVE_BACKWARD":
        drone_z += DRONE_SPEED
    elif stable_gesture == "MOVE_LEFT":
        drone_x -= DRONE_SPEED

    # clamp within world
    r = math.sqrt(drone_x**2 + drone_z**2)
    if r > WORLD_RADIUS:
        scale = WORLD_RADIUS / r
        drone_x *= scale
        drone_z *= scale


# ------------------ SIMULATOR DRAWING (same as your original) ------------------

def draw_sim(sim):
    """Draw 3D-ish grid, blue quad-drone and green radar widget."""
    sim[:] = 0
    h, w, _ = sim.shape
    cx, ground_y = w // 2, int(h * 0.75)
    horizon_y = int(h * 0.25)

    # ---------- perspective ground grid ----------
    num_lines = 20
    for i in range(-num_lines, num_lines + 1):
        x_bottom = cx + i * 30
        x_top = cx + int(i * 10)
        cv2.line(sim, (x_bottom, ground_y), (x_top, horizon_y), (50, 50, 50), 1)

    for j in range(1, 10):
        t = j / 10.0
        y = int(horizon_y + t * (ground_y - horizon_y))
        x_span = int((1 - t) * (w * 0.45))
        cv2.line(sim, (cx - x_span, y), (cx + x_span, y), (40, 40, 40), 1)

    # ---------- map drone world position ----------
    span_x = w * 0.4
    sx = int(cx + (drone_x / WORLD_RADIUS) * span_x)

    z_norm = (drone_z + WORLD_RADIUS) / (2 * WORLD_RADIUS)
    sy = int(horizon_y + z_norm * (ground_y - horizon_y))

    # ---------- blue quad-drone ----------
    body_w, body_h = 40, 18
    body_color = (255, 0, 0)  # blue in BGR

    # body
    cv2.rectangle(sim,
                  (sx - body_w // 2, sy - body_h // 2),
                  (sx + body_w // 2, sy + body_h // 2),
                  body_color, -1)
    cv2.rectangle(sim,
                  (sx - body_w // 2, sy - body_h // 2),
                  (sx + body_w // 2, sy + body_h // 2),
                  (255, 255, 255), 2)

    # arms + rotors
    arm_len = 28
    rotor_r = 6
    arm_color = (255, 255, 255)

    # front, back, left, right arms
    arms = [
        ((sx, sy - body_h // 2), (sx, sy - body_h // 2 - arm_len)),  # front
        ((sx, sy + body_h // 2), (sx, sy + body_h // 2 + arm_len)),  # back
        ((sx - body_w // 2, sy), (sx - body_w // 2 - arm_len, sy)),  # left
        ((sx + body_w // 2, sy), (sx + body_w // 2 + arm_len, sy)),  # right
    ]
    rotors = []

    for (x0, y0), (x1, y1) in arms:
        cv2.line(sim, (x0, y0), (x1, y1), arm_color, 2)
        rotors.append((x1, y1))

    for (rx, ry) in rotors:
        cv2.circle(sim, (rx, ry), rotor_r, (255, 255, 255), 2)
        cv2.circle(sim, (rx, ry), rotor_r - 2, (255, 255, 255), 1)

    # ---------- green radar widget (top-right) ----------
    radar_cx, radar_cy = w - 100, 90
    radar_r = 60
    t = time.time()

    # outer circle
    cv2.circle(sim, (radar_cx, radar_cy), radar_r, (0, 255, 0), 2)

    # inner fading rings
    for i in range(1, 4):
        r = int(radar_r * (i / 4.0))
        cv2.circle(sim, (radar_cx, radar_cy), r, (0, 120, 0), 1)

    # spinning spokes
    num_spokes = 18
    for i in range(num_spokes):
        angle = (i / num_spokes) * 2 * math.pi + t * 0.8
        x_end = int(radar_cx + radar_r * math.cos(angle))
        y_end = int(radar_cy + radar_r * math.sin(angle))
        cv2.line(sim, (radar_cx, radar_cy), (x_end, y_end), (0, 200, 0), 1)

    # radial sweep line (brighter)
    sweep_angle = t * 1.5
    sx2 = int(radar_cx + radar_r * math.cos(sweep_angle))
    sy2 = int(radar_cy + radar_r * math.sin(sweep_angle))
    cv2.line(sim, (radar_cx, radar_cy), (sx2, sy2), (0, 255, 0), 2)

    # ---------- HUD text ----------
    cv2.putText(sim, "Gesture-Driven 3D Drone Simulator",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(sim, f"Gesture: {stable_gesture}",
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.putText(sim, f"Drone: {drone_state}",
                (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.putText(sim, f"Pos: x={drone_x:.2f}  z={drone_z:.2f}",
                (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.putText(sim, "Controls:",
                (20, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    cv2.putText(sim, "Rock = LAND, Open palm = HOVER",
                (20, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    cv2.putText(sim, "Scissors = FORWARD, Index = BACKWARD, 3 fingers = LEFT",
                (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    cv2.putText(sim, "Press 'q' to quit",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)


# ------------------ MAIN LOOP ------------------

def main():
    global current_gesture

    cap = cv2.VideoCapture(0)
    cap.set(3, CAM_W)
    cap.set(4, CAM_H)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CAM_W, CAM_H))

        # Create mask and find contour
        mask = skin_mask_from_bbox(frame)
        # optional debug image to draw contours & defects
        debug = frame.copy()

        contour = find_largest_contour(mask)

        # estimate finger count from contour
        finger_count = estimate_finger_count_from_contour(contour, drawing=debug)

        # map to gestures
        current_gesture = classify_gesture_from_count(finger_count)
        update_stable_gesture(current_gesture)

        # Draw contour and finger count on webcam preview
        if contour is not None:
            cv2.drawContours(debug, [contour], -1, (0, 128, 255), 2)
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.putText(debug, f"Fingers: {finger_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(debug, f"Detected: {current_gesture}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Update drone state
        update_drone()

        # Draw simulator
        sim = np.zeros((SIM_H, SIM_W, 3), dtype=np.uint8)
        draw_sim(sim)

        # Combine side-by-side
        combined = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)
        combined[:, :SIM_W] = sim
        combined[:, SIM_W:] = debug

        cv2.imshow("Gesture-Driven Drone Simulator (OpenCV)", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

