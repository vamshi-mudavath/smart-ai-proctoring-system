# Smart AI-Based Online Proctoring System

**Python · OpenCV · YOLOv8 · Tkinter · Computer Vision**

A desktop exam app that watches the candidate through the webcam and flags malpractice in real time. It covers face authentication, phone and book detection, multiple-person detection and tab-switch monitoring. Every violation is scored and logged with a timestamp, and the exam ends automatically when the score crosses a threshold.

### ▶ [Try the live browser demo](https://vamshi-mudavath.github.io/smart-ai-proctoring-system/). It uses your webcam, and nothing is uploaded.

---

## Problem statement
Online exams are easy to cheat in: candidates can use phones, notes, another person, or simply switch to a browser tab. Human invigilators can't watch hundreds of webcams at once. This system automates first-line invigilation so a human only needs to review the flagged sessions.

## Features
| Feature | How it works |
|---|---|
| **Face authentication** | Before the exam, the candidate's face is registered with OpenCV **YuNet** (detection) and **SFace** (recognition). During the exam the face is re-verified every 10 seconds; a mismatch is a violation. |
| **Real-time object detection** | **YOLOv8** (Ultralytics, COCO classes) detects *cell phones*, *books* and *people* in the webcam feed. |
| **Multiple-face detection** | More than one face (YuNet) or more than one person (YOLO) in view is flagged. |
| **Face-absent detection** | No visible face (candidate left or looked away) is flagged. |
| **Tab-switch monitoring** | The app checks whether the exam window is the active window. Switching to another app or tab is flagged immediately. |
| **Suspicious-activity score** | Each violation adds points (see below). A live meter shows the score and a Low / Medium / High risk level. |
| **Timestamped violation log** | Every violation is written to `logs/violations_<name>_<date>.csv` with time, type, points and running score. |
| **Automatic termination** | When the score reaches **30**, the exam ends and a report is shown. |

### Scoring rules
| Violation | Points |
|---|---|
| Face does not match the registered candidate | 10 |
| Mobile phone detected | 8 |
| Exam window lost focus (tab / app switch) | 6 |
| Multiple faces / people | 5 |
| Book or notes detected | 4 |
| No face visible | 2 |

To avoid false alarms, a camera violation must appear in **3 consecutive checks** before it counts, and the same violation is counted at most **once every 5 seconds**. All values live in [`src/proctor/config.py`](src/proctor/config.py).

## Tech stack
| Area | Tools |
|---|---|
| Language | Python 3 |
| Face detection and recognition | OpenCV `FaceDetectorYN` (YuNet) and `FaceRecognizerSF` (SFace) |
| Object detection | YOLOv8n via Ultralytics |
| Desktop UI | Tkinter + Pillow |
| Tab-switch detection | Windows API (`GetForegroundWindow`) via `ctypes`, with a Tk focus fallback on other systems |
| Web demo | TensorFlow.js (BlazeFace + COCO-SSD) on GitHub Pages |
| Testing | `unittest` |

## How it works
```
Webcam frame ─┬─► YuNet ──► faces: 0 / 1 / many ──┐
              ├─► SFace (every 10 s) ─► same person? ─┤
              └─► YOLOv8 (every 5th frame) ─► phone / book / people ─┤
Window focus check (every 40 ms) ─► tab switch? ───────┤
                                                        ▼
                         ViolationMonitor (src/proctor/monitor.py)
             confirm over 3 checks → 5 s cooldown → add points → CSV log
                                                        │
                                   score ≥ 30 ? ─► terminate exam + report
```
- The camera and AI run in a background thread, so the window stays responsive.
- YOLO runs on every 5th frame to keep it smooth on a laptop CPU.
- All the scoring rules are separate from the camera code and covered by unit tests.

## Repository structure
```
smart-ai-proctoring-system/
├── src/
│   ├── app.py                # Tkinter exam app: register → exam → report
│   └── proctor/
│       ├── config.py         # thresholds, points, model locations
│       ├── face_auth.py      # YuNet face detection + SFace face authentication
│       ├── objects.py        # YOLOv8 detection + camera-to-violation rules
│       ├── focus.py          # tab / window switch detection
│       └── monitor.py        # scoring, timestamped CSV log, auto-termination
├── tests/
│   └── test_monitor.py       # 8 unit tests for the scoring and detection rules
├── docs/
│   └── index.html            # live browser demo (GitHub Pages)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run
You need Python 3.10+ and a webcam. The first run downloads the models: YuNet (~0.2 MB), SFace (~39 MB) and YOLOv8n (~6 MB).
```bash
git clone https://github.com/vamshi-mudavath/smart-ai-proctoring-system.git
cd smart-ai-proctoring-system
pip install -r requirements.txt

python src/app.py                        # start the proctoring app
python -m unittest discover tests        # run the tests
```
**Using the app:** enter your name, then **Register face** while looking at the camera, then **Start exam**. Answer the 5 sample questions while the system monitors you. To see the detections, try holding up a phone, letting someone lean into view, or switching windows.

## Privacy
Everything runs locally. No video is stored or uploaded. Only the face embedding (`registered_faces/`, a list of numbers rather than a photo) and the violation log (`logs/`) are saved on your computer, and both are excluded from Git.

## Limitations and next steps
- Gaze and head-pose tracking (to detect looking at a second screen) is not included yet.
- Tab-switch detection is most reliable on Windows; on macOS and Linux it relies on Tk focus events.
- The YOLO model is general-purpose (COCO), so small or partly hidden phones can be missed. Fine-tuning it on exam-room images would improve this.
- Next steps: audio monitoring (a second voice), a web dashboard for invigilators to review flagged sessions, and gaze estimation.

## Background
This is a rebuilt and extended version of our B.Tech academic project at CMR College of Engineering & Technology, Hyderabad, originally developed by **J. Vinayak**, **D. Varaprasad** and **M. Vamshi**.

---
**Vamshi Mudavath** · [LinkedIn](https://www.linkedin.com/in/vamshi-mudavath-225277447) · [GitHub](https://github.com/vamshi-mudavath)
