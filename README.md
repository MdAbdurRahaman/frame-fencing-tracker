# Frame Fencing Room Timer

This project marks a specific area of a room in a camera view and detects whether a known or unknown person enters that marked area. The timer starts only when the person enters the marked area and stops only after the person leaves the marked area or stays unseen longer than the configured exit grace time.

## Features

- Draw a polygon frame/fence area on camera view
- Detect known people from images in `known_faces/`
- Label unknown people as `Unknown`
- Start timing only when face/person is inside the marked area
- Continue timing during short recognition interruptions caused by occlusion, lighting, or environment
- Stop timing when the person exits the marked area or is missing for too long
- Save entry/exit/duration records to CSV log

## Project Structure

```text
frame_fencing_attendance/
├── app.py
├── mark_area.py
├── encode_faces.py
├── requirements.txt
├── README.md
├── .gitignore
├── known_faces/
│   └── put images here: name_1.jpg, name_2.jpg
├── data/
│   ├── roi.json              # created by mark_area.py
│   └── known_encodings.pkl   # created by encode_faces.py
└── logs/
    └── attendance_log.csv    # created automatically
```

## Setup

### 1. Create virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / Jetson / Ubuntu:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If `face-recognition` fails to install on Windows, install CMake first:

```bash
pip install cmake dlib face-recognition
```

On Ubuntu/Jetson, install system packages first:

```bash
sudo apt update
sudo apt install -y cmake build-essential python3-dev
pip install -r requirements.txt
```

## How to Use

### Step 1: Add known faces

Put known person images inside `known_faces/`.

Example:

```text
known_faces/
├── rahim_1.jpg
├── rahim_2.jpg
├── karim_1.jpg
```

The name before the first underscore is used as the person's name.

Examples:

- `rahim_1.jpg` -> Rahim
- `karim_front.jpg` -> Karim

### Step 2: Encode known faces

```bash
python encode_faces.py
```

This creates:

```text
data/known_encodings.pkl
```

### Step 3: Mark the specific room area

```bash
python mark_area.py
```

Instructions:

- Left click points around the target area
- Press `s` to save the area
- Press `r` to reset points
- Press `q` to quit

This creates:

```text
data/roi.json
```

### Step 4: Run detection and timing

```bash
python app.py
```

Optional camera index:

```bash
python app.py --camera 0
```

Optional RTSP/IP camera:

```bash
python app.py --camera "rtsp://username:password@camera-ip:554/stream1"
```

## Important Timing Logic

The timer starts when a recognized or unknown face is detected inside the marked polygon area.

The timer does not immediately stop if recognition is interrupted. For example, if a person is inside the area but their face is blocked for a short time, the timer continues.

The timer stops when:

1. The person is detected outside the marked polygon, or
2. The person is not seen for more than `EXIT_GRACE_SECONDS`.

You can change this value in `app.py`:

```python
EXIT_GRACE_SECONDS = 8
```

Increase it if recognition is often interrupted.

## Output Log

Logs are saved in:

```text
logs/attendance_log.csv
```

Columns:

```text
name,status,entry_time,exit_time,duration_seconds,duration_readable
```

## GitHub Upload Guide

### 1. Open terminal inside the project folder

```bash
cd frame_fencing_attendance
```

### 2. Initialize Git

```bash
git init
git add .
git commit -m "Initial frame fencing room timer project"
```

### 3. Create a new GitHub repository

Go to GitHub and create a new empty repository, for example:

```text
frame-fencing-room-timer
```

Do not add README from GitHub because this project already has one.

### 4. Connect local project to GitHub

Replace `YOUR_USERNAME` with your GitHub username:

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/frame-fencing-room-timer.git
git push -u origin main
```

## Notes

For best accuracy:

- Use clear face images in `known_faces/`
- Add multiple images per known person
- Keep camera fixed
- Mark the area carefully
- Use good lighting
- Increase `EXIT_GRACE_SECONDS` if people are often temporarily hidden
