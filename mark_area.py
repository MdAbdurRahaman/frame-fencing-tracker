import json
from pathlib import Path

import cv2

DATA_DIR = Path("data")
ROI_PATH = DATA_DIR / "roi.json"

points = []


def mouse_callback(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"Point added: {x}, {y}")


def draw_points(frame):
    for point in points:
        cv2.circle(frame, tuple(point), 5, (0, 255, 0), -1)

    if len(points) > 1:
        for i in range(len(points) - 1):
            cv2.line(frame, tuple(points[i]), tuple(points[i + 1]), (0, 255, 0), 2)

    if len(points) > 2:
        cv2.line(frame, tuple(points[-1]), tuple(points[0]), (0, 255, 0), 2)

    instructions = [
        "Left click: add polygon point",
        "s: save area | r: reset | q: quit",
    ]
    y = 30
    for text in instructions:
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 30


def main():
    global points
    DATA_DIR.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera.")
        return

    cv2.namedWindow("Mark Room Area")
    cv2.setMouseCallback("Mark Room Area", mouse_callback)

    print("Mark the specific room area.")
    print("Left click around the area. Press s to save, r to reset, q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read frame.")
            break

        display = frame.copy()
        draw_points(display)
        cv2.imshow("Mark Room Area", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if len(points) < 3:
                print("Need at least 3 points to save a polygon area.")
                continue
            with open(ROI_PATH, "w") as f:
                json.dump({"points": points}, f, indent=4)
            print(f"Saved ROI to {ROI_PATH}")
            break
        elif key == ord("r"):
            points = []
            print("Points reset.")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
