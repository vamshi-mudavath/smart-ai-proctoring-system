"""Smart AI-Based Online Proctoring System: desktop exam app (Tkinter).

Run from the project folder:
    python src/app.py
Flow: enter name -> register face -> take the exam while the system watches -> report.
"""
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from proctor.config import FACE_DIR, LOG_DIR, YOLO_WEIGHTS, ProctorConfig
from proctor.face_auth import FaceAuthenticator
from proctor.focus import exam_window_is_active
from proctor.monitor import LABELS, ViolationMonitor
from proctor.objects import ObjectDetector, violations_from

QUESTIONS = [
    ("Which library provides the YOLO object detector used in this project?", ["NumPy", "Ultralytics", "Seaborn", "Flask"], 1),
    ("What does a confusion matrix show?", ["Training time", "Correct vs wrong predictions per class", "Feature importance", "Learning rate"], 1),
    ("Which metric balances precision and recall?", ["Accuracy", "F1 score", "MSE", "R-squared"], 1),
    ("In Python, which keyword defines a function?", ["func", "def", "lambda only", "function"], 1),
    ("Which algorithm is unsupervised?", ["Linear regression", "K-means clustering", "Logistic regression", "Decision tree"], 1),
]

BG, INK, MUTED, OK, WARN, BAD = "#0f1720", "#eef2f6", "#94a3b8", "#22c55e", "#f59e0b", "#ef4444"
VIEW_W, VIEW_H = 560, 420


class ProctorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = ProctorConfig()
        root.title("Smart AI Proctoring System")
        root.configure(bg=BG)
        root.geometry("1100x680")
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.cap = cv2.VideoCapture(0)
        self.frame = None
        self.faces = None
        self.auth = None
        self.yolo = None
        self.monitor = None
        self.results = queue.Queue()
        self.running = False
        self.focus_lost = False
        self.pause_focus_checks = False
        self.answers = {}
        self.q_index = 0

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Score.Horizontal.TProgressbar", troughcolor="#1e293b", background=OK, thickness=14)

        self.build_start_screen()
        threading.Thread(target=self.load_models, daemon=True).start()
        self.preview_loop()

    # ---------- setup ----------
    def load_models(self):
        try:
            self.set_status("Loading face models (first run downloads them)...")
            self.auth = FaceAuthenticator(self.cfg.face_match_threshold)
            self.set_status("Loading YOLO object detector...")
            self.yolo = ObjectDetector(YOLO_WEIGHTS, self.cfg.object_confidence)
            self.set_status("Ready. Enter your name, look at the camera and click Register face.")
            self.root.after(0, lambda: self.register_btn.config(state="normal"))
        except Exception as err:  # shown in the UI instead of crashing
            self.set_status(f"Could not load models: {err}")

    def set_status(self, text):
        self.root.after(0, lambda: self.status.config(text=text))

    def clear(self):
        for w in self.root.winfo_children():
            w.destroy()

    def label(self, parent, text, size=11, color=INK, bold=False, **kw):
        return tk.Label(parent, text=text, bg=BG, fg=color, font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

    # ---------- screen 1: registration ----------
    def build_start_screen(self):
        self.clear()
        self.label(self.root, "Smart AI-Based Online Proctoring System", 20, bold=True).pack(pady=(18, 2))
        self.label(self.root, "Face authentication · object detection · tab-switch monitoring", 11, MUTED).pack()
        body = tk.Frame(self.root, bg=BG); body.pack(pady=14)
        self.video = tk.Label(body, bg="#000"); self.video.grid(row=0, column=0, rowspan=6, padx=16)
        self.label(body, "Candidate name", bold=True).grid(row=0, column=1, sticky="w")
        self.name_var = tk.StringVar()
        tk.Entry(body, textvariable=self.name_var, font=("Segoe UI", 12), width=28).grid(row=1, column=1, sticky="w", pady=(2, 12))
        self.register_btn = tk.Button(body, text="Register face", font=("Segoe UI", 11, "bold"), bg="#2563eb", fg="white",
                                      relief="flat", padx=14, pady=6, state="disabled", command=self.register_face)
        self.register_btn.grid(row=2, column=1, sticky="w")
        self.start_btn = tk.Button(body, text="Start exam", font=("Segoe UI", 11, "bold"), bg=OK, fg="black",
                                   relief="flat", padx=14, pady=6, state="disabled", command=self.start_exam)
        self.start_btn.grid(row=3, column=1, sticky="w", pady=10)
        rules = ("Rules: stay alone in view, keep your face visible, no phones or books,\n"
                 "and do not leave this window. Violations add points; at "
                 f"{self.cfg.termination_threshold} points the exam ends.")
        self.label(body, rules, 10, MUTED, justify="left").grid(row=4, column=1, sticky="w")
        self.status = self.label(self.root, "Starting camera...", 10, WARN)
        self.status.pack(pady=4)

    def preview_loop(self):
        """Show the camera before the exam starts (exam uses the worker thread)."""
        if self.running:
            return
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            shown = frame.copy()
            if self.auth is not None:
                for f in self.auth.detect(frame):
                    x, y, w, h = map(int, f[:4])
                    cv2.rectangle(shown, (x, y), (x + w, y + h), (34, 197, 94), 2)
            self.show(shown)
        elif self.status.winfo_exists():
            self.status.config(text="No camera found. Connect a webcam and restart the app.", fg=BAD)
        self.root.after(30, self.preview_loop)

    def register_face(self):
        name = self.name_var.get().strip()
        if not name:
            self.status.config(text="Please enter your name first.", fg=WARN); return
        ok, msg = self.auth.register(self.frame)
        self.status.config(text=msg, fg=OK if ok else BAD)
        if ok:
            self.auth.save_reference(FACE_DIR / f"{name.replace(' ', '_')}.npy")
            self.start_btn.config(state="normal")

    # ---------- screen 2: exam ----------
    def start_exam(self):
        self.candidate = self.name_var.get().strip()
        self.monitor = ViolationMonitor(self.candidate, self.cfg, LOG_DIR)
        self.deadline = time.time() + self.cfg.exam_minutes * 60
        self.running = True
        self.build_exam_screen()
        threading.Thread(target=self.worker, daemon=True).start()
        self.ui_loop()

    def build_exam_screen(self):
        self.clear()
        top = tk.Frame(self.root, bg=BG); top.pack(fill="x", padx=16, pady=(12, 4))
        self.label(top, f"Candidate: {self.candidate}", 13, bold=True).pack(side="left")
        self.timer = self.label(top, "", 13, bold=True); self.timer.pack(side="right")
        body = tk.Frame(self.root, bg=BG); body.pack(fill="both", expand=True, padx=16)
        left = tk.Frame(body, bg=BG); left.pack(side="left", anchor="n")
        self.video = tk.Label(left, bg="#000"); self.video.pack()
        self.score_lbl = self.label(left, "", 12, bold=True); self.score_lbl.pack(anchor="w", pady=(8, 2))
        self.bar = ttk.Progressbar(left, length=VIEW_W, maximum=self.cfg.termination_threshold,
                                   style="Score.Horizontal.TProgressbar"); self.bar.pack()
        right = tk.Frame(body, bg=BG); right.pack(side="left", fill="both", expand=True, padx=(18, 0))
        self.q_frame = tk.Frame(right, bg="#111c28", padx=14, pady=12); self.q_frame.pack(fill="x")
        self.label(right, "Violation log", 12, bold=True).pack(anchor="w", pady=(14, 4))
        self.log = tk.Listbox(right, bg="#111c28", fg=INK, font=("Consolas", 10), height=12, borderwidth=0)
        self.log.pack(fill="both", expand=True)
        self.show_question()

    def show_question(self):
        for w in self.q_frame.winfo_children():
            w.destroy()
        q, options, _ = QUESTIONS[self.q_index]
        tk.Label(self.q_frame, text=f"Question {self.q_index + 1} of {len(QUESTIONS)}", bg="#111c28", fg=MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w")
        tk.Label(self.q_frame, text=q, bg="#111c28", fg=INK, font=("Segoe UI", 12, "bold"), wraplength=420,
                 justify="left").pack(anchor="w", pady=(2, 8))
        var = tk.IntVar(value=self.answers.get(self.q_index, -1))
        for i, opt in enumerate(options):
            tk.Radiobutton(self.q_frame, text=opt, variable=var, value=i, bg="#111c28", fg=INK, selectcolor="#1e293b",
                           activebackground="#111c28", font=("Segoe UI", 11),
                           command=lambda i=i: self.answers.__setitem__(self.q_index, i)).pack(anchor="w")
        last = self.q_index == len(QUESTIONS) - 1
        tk.Button(self.q_frame, text="Submit exam" if last else "Next", font=("Segoe UI", 11, "bold"), relief="flat",
                  bg=OK if last else "#2563eb", fg="black" if last else "white", padx=12,
                  command=self.finish if last else self.next_question).pack(anchor="e", pady=(8, 0))

    def next_question(self):
        self.q_index += 1
        self.show_question()

    def worker(self):
        """Camera + AI loop: runs in the background so the window stays responsive."""
        n, last_identity_check, objects, identity_ok = 0, 0.0, [], None
        while self.running and not self.monitor.terminated:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05); continue
            n += 1
            faces = self.auth.detect(frame)
            if n % self.cfg.yolo_every_n_frames == 0:
                objects = self.yolo.detect(frame)
            # identity is re-checked every few seconds; the last result is kept in between
            if len(faces) != 1:
                identity_ok, last_identity_check = None, 0.0
            elif time.time() - last_identity_check >= self.cfg.identity_check_interval:
                identity_ok = self.auth.is_candidate(frame, faces[0])
                last_identity_check = time.time()
            active = violations_from(len(faces), objects, identity_ok)
            if self.focus_lost:
                active.add("tab_switch")
            new = self.monitor.observe(active)
            self.results.put((frame, faces, objects, new))
        self.running = False

    def ui_loop(self):
        if not self.timer.winfo_exists():
            return
        # tab / window switch check
        if not self.pause_focus_checks:
            self.focus_lost = not exam_window_is_active(self.root)
        latest = None
        while not self.results.empty():
            latest = self.results.get()
            for v in latest[3]:
                self.log.insert(0, f"{v.timestamp[11:]}  +{v.points:<2} {v.description}")
                self.log.itemconfig(0, fg=BAD if v.points >= 6 else WARN)
        if latest:
            frame, faces, objects, _ = latest
            for f in faces:
                x, y, w, h = map(int, f[:4])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94) if len(faces) == 1 else (68, 68, 239), 2)
            for d in objects:
                if d.label != "person":
                    x1, y1, x2, y2 = d.box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (68, 68, 239), 2)
                    cv2.putText(frame, f"{d.label} {d.confidence:.0%}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (68, 68, 239), 2)
            self.show(frame)
        score, limit = self.monitor.score, self.cfg.termination_threshold
        colour = OK if self.monitor.risk_level == "Low" else WARN if self.monitor.risk_level == "Medium" else BAD
        ttk.Style().configure("Score.Horizontal.TProgressbar", background=colour)
        self.bar["value"] = min(score, limit)
        self.score_lbl.config(text=f"Suspicious-activity score: {score} / {limit}   Risk: {self.monitor.risk_level}", fg=colour)
        left = max(0, int(self.deadline - time.time()))
        self.timer.config(text=f"Time left {left // 60:02d}:{left % 60:02d}")
        if self.monitor.terminated or left == 0:
            self.finish()
            return
        self.root.after(40, self.ui_loop)

    # ---------- screen 3: report ----------
    def finish(self):
        self.running = False
        correct = sum(1 for i, (_, _, ans) in enumerate(QUESTIONS) if self.answers.get(i) == ans)
        s = self.monitor.summary()
        self.clear()
        title = "Exam terminated: violation limit reached" if s["terminated"] else "Exam submitted"
        self.label(self.root, title, 20, BAD if s["terminated"] else OK, bold=True).pack(pady=(40, 10))
        lines = [f"Candidate: {s['candidate']}",
                 f"Answers correct: {correct} / {len(QUESTIONS)}" + ("  (not graded: exam terminated)" if s["terminated"] else ""),
                 f"Suspicious-activity score: {s['score']}  ·  Risk: {s['risk']}",
                 f"Violations recorded: {s['violations']}"]
        lines += [f"   • {LABELS[k]}: {c}" for k, c in s["by_type"].items()]
        lines.append(f"Full log with timestamps: {s['log_file']}")
        for line in lines:
            self.label(self.root, line, 12, justify="left").pack(anchor="w", padx=120, pady=2)
        tk.Button(self.root, text="Close", font=("Segoe UI", 11, "bold"), relief="flat", bg="#2563eb", fg="white",
                  padx=16, pady=6, command=self.quit).pack(pady=24)

    # ---------- helpers ----------
    def show(self, frame):
        if not self.video.winfo_exists():
            return
        rgb = cv2.cvtColor(cv2.resize(frame, (VIEW_W, VIEW_H)), cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video.configure(image=img)
        self.video.image = img

    def quit(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    ProctorApp(root)
    root.mainloop()
