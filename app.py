import argparse
import csv
import json
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

DATA_DIR = Path("data")
LOG_DIR = Path("logs")
ROI_PATH = DATA_DIR / "roi.json"
ENCODINGS_PATH = DATA_DIR / "known_encodings.pkl"
LOG_PATH = LOG_DIR / "attendance_log.csv"

# If recognition is interrupted briefly, timer continues for this many seconds.
EXIT_GRACE_SECONDS = 8

# Smaller value means stricter face match.
FACE_MATCH_TOLERANCE = 0.48

# Process every Nth frame for better performance.
PROCESS_EVERY_N_FRAMES = 3


@dataclass
class PresenceSession:
    name: str
    status: str
    entry_time: datetime
    last_seen_time: datetime
    last_inside_time: datetime
    inside: bool = True
    total_seconds: float = 0.0
    previous_update_time: float = field(default_factory=time.time)

    def update_timer(self):
        now = time.time()
        if self.inside:
            self.total_seconds += now - self.previous_update_time
        self.previous_update_time = now


def ensure_log_file():
    LOG_DIR.mkdir(exist_ok=True)
    if not LOG_PATH.exists():
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "name",
                "status",
                "entry_time",
                "exit_time",
                "duration_seconds",
                "duration_readable",
            ])


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_log(session: PresenceSession, exit_time: datetime):
    ensure_log_file()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            session.name,
            session.status,
            session.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
            exit_time.strftime("%Y-%m-%d %H:%M:%S"),
            round(session.total_seconds, 2),
            format_duration(session.total_seconds),
        ])


def load_roi() -> np.ndarray:
    if not ROI_PATH.exists():
        raise FileNotFoundError("ROI not found. Run: python mark_area.py")
    with open(ROI_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    points = np.array(data["points"], dtype=np.int32)
    if len(points) < 3:
        raise ValueError("ROI must have at least 3 points.")
    return points


def load_known_faces():
    if not ENCODINGS_PATH.exists():
        print("Known encodings not found. Unknown-only mode enabled.")
        print("To add known people, add images to known_faces/ and run: python encode_faces.py")
        return [], []

    with open(ENCODINGS_PATH, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]


def point_inside_polygon(point: Tuple[int, int], polygon: np.ndarray) -> bool:
    result = cv2.pointPolygonTest(polygon, point, False)
    return result >= 0


def recognize_face(face_encoding, known_encodings, known_names):
    if not known_encodings:
        return "Unknown", "unknown"

    distances = face_recognition.face_distance(known_encodings, face_encoding)
    best_index = int(np.argmin(distances))
    best_distance = distances[best_index]

    if best_distance <= FACE_MATCH_TOLERANCE:
        return known_names[best_index], "known"
    return "Unknown", "unknown"


def session_key(name: str, status: str) -> str:
    # Unknown is grouped as one active unknown session. For multiple unknown people,
    # use a stronger tracker model. This simple project is best for one person at a time.
    return f"{status}:{name}"


def draw_roi(frame, roi_points):
    overlay = frame.copy()
    cv2.polylines(frame, [roi_points], isClosed=True, color=(0, 255, 255), thickness=3)
    cv2.fillPoly(overlay, [roi_points], color=(0, 255, 255))
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)


def draw_sessions(frame, sessions: Dict[str, PresenceSession]):
    x, y = 20, 90
    cv2.putText(frame, "Active Inside Area:", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y += 30
    for session in sessions.values():
        session.update_timer()
        text = f"{session.name} ({session.status}) - {format_duration(session.total_seconds)}"
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        y += 28


def start_or_update_session(
    sessions: Dict[str, PresenceSession],
    name: str,
    status: str,
    now_dt: datetime,
):
    key = session_key(name, status)
    if key not in sessions:
        sessions[key] = PresenceSession(
            name=name,
            status=status,
            entry_time=now_dt,
            last_seen_time=now_dt,
            last_inside_time=now_dt,
            inside=True,
        )
        print(f"ENTER: {name} at {now_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        session = sessions[key]
        session.last_seen_time = now_dt
        session.last_inside_time = now_dt
        session.inside = True


def stop_session(sessions: Dict[str, PresenceSession], key: str, reason: str):
    session = sessions[key]
    session.update_timer()
    exit_time = datetime.now()
    write_log(session, exit_time)
    print(
        f"EXIT: {session.name} at {exit_time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Duration: {format_duration(session.total_seconds)} | Reason: {reason}"
    )
    del sessions[key]


def parse_camera(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser(description="Frame fencing room timer")
    parser.add_argument("--camera", default="0", help="Camera index or RTSP/video path")
    args = parser.parse_args()

    roi_points = load_roi()
    known_encodings, known_names = load_known_faces()
    ensure_log_file()

    cap = cv2.VideoCapture(parse_camera(args.camera))
    if not cap.isOpened():
        print("Could not open camera/video source.")
        return

    sessions: Dict[str, PresenceSession] = {}
    frame_count = 0
    last_detected_keys_inside = set()

    print("Running. Press q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read frame.")
            break

        frame_count += 1
        now_dt = datetime.now()
        detected_keys_inside = set()
        detected_keys_outside = set()

        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small, model="hog")
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                top *= 2
                right *= 2
                bottom *= 2
                left *= 2

                name, status = recognize_face(face_encoding, known_encodings, known_names)
                key = session_key(name, status)

                center_x = (left + right) // 2
                center_y = (top + bottom) // 2
                inside = point_inside_polygon((center_x, center_y), roi_points)

                color = (0, 255, 0) if inside else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                label = f"{name} - {'INSIDE' if inside else 'OUTSIDE'}"
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.circle(frame, (center_x, center_y), 4, color, -1)

                if inside:
                    detected_keys_inside.add(key)
                    start_or_update_session(sessions, name, status, now_dt)
                else:
                    detected_keys_outside.add(key)

            last_detected_keys_inside = detected_keys_inside

        # Stop immediately if same person is detected outside the marked area.
        for key in list(detected_keys_outside):
            if key in sessions:
                stop_session(sessions, key, "detected outside marked area")

        # Do not stop during short interruption. Stop only after grace period.
        for key in list(sessions.keys()):
            session = sessions[key]
            seconds_since_inside = (now_dt - session.last_inside_time).total_seconds()
            if seconds_since_inside > EXIT_GRACE_SECONDS:
                stop_session(sessions, key, f"not seen inside for {EXIT_GRACE_SECONDS} seconds")

        draw_roi(frame, roi_points)
        draw_sessions(frame, sessions)

        cv2.putText(
            frame,
            "q: quit",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.imshow("Frame Fencing Room Timer", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Close active sessions when app quits.
    for key in list(sessions.keys()):
        stop_session(sessions, key, "app closed")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
