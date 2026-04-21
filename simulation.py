import os
import time
import random
import threading
import tkinter as tk
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from datetime import datetime
from PIL import Image, ImageTk
from feature_extraction import _time_features, _freq_features

MODEL_PATH  = "model.pkl"
SCALER_PATH = "scaler.pkl"
NORMAL_DIR  = "training-data/normal"
FAULT_DIRS  = ["training-data/fault1", "training-data/fault2", "training-data/fault3"]
IMG_NORMAL  = "KakaoTalk_20260421_000350990.jpg"
IMG_FAULT   = "KakaoTalk_20260421_000350990_01.jpg"

BG       = "#1a1a2e"
PANEL_BG = "#16213e"
ACCENT   = "#0f3460"
GREEN    = "#00e676"
RED      = "#ff1744"
WHITE    = "#e0e0e0"


class SimApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Motor Anomaly Detection - Simulation")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.model  = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)

        self.normal_files = sorted(
            os.path.join(NORMAL_DIR, f)
            for f in os.listdir(NORMAL_DIR) if f.endswith(".csv")
        )
        self.fault_files = []
        for d in FAULT_DIRS:
            if os.path.exists(d):
                self.fault_files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".csv")]

        self.running    = False
        self.force_fault = False  # 토글 상태
        self._build_ui()
        self._load_images()
        self._set_status("NORMAL", 0.0)

    def _panel(self, parent, title, side=tk.LEFT):
        f = tk.Frame(parent, bg=PANEL_BG, bd=2, relief=tk.FLAT)
        f.pack(side=side, fill=tk.BOTH, expand=True, padx=6, pady=6)
        tk.Label(f, text=title, font=("Arial", 11, "bold"),
                 bg=PANEL_BG, fg=WHITE).pack(pady=(8, 4))
        return f

    def _build_ui(self):
        tk.Label(self.root, text="Motor Anomaly Detection  |  Simulation",
                 font=("Arial", 16, "bold"), bg=BG, fg=WHITE).pack(pady=(12, 4))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill=tk.BOTH, expand=True)

        # 왼쪽: 모터 사진
        left = self._panel(body, "Motor State")
        self.img_label = tk.Label(left, bg=PANEL_BG)
        self.img_label.pack(padx=10, pady=6)
        self.motor_status = tk.Label(left, text="NORMAL",
                                     font=("Arial", 15, "bold"), bg=PANEL_BG, fg=GREEN)
        self.motor_status.pack(pady=4)

        # 가운데: 파형
        mid = self._panel(body, "Vibration Waveform (X-axis)")
        fig, self.ax = plt.subplots(figsize=(4.2, 3), facecolor=PANEL_BG)
        self.ax.set_facecolor(ACCENT)
        self.ax.tick_params(colors=WHITE, labelsize=8)
        for sp in self.ax.spines.values():
            sp.set_color("#444")
        self.ax.set_xlim(0, 200)
        self.ax.set_ylim(-0.3, 0.3)
        self.ax.set_xlabel("Sample", color=WHITE, fontsize=9)
        self.ax.set_ylabel("Accel (g)", color=WHITE, fontsize=9)
        self.line_n, = self.ax.plot([], [], color="#00bfff", lw=1)
        self.waveform_canvas = FigureCanvasTkAgg(fig, master=mid)
        self.waveform_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # 오른쪽: 결과
        right = self._panel(body, "Detection Result")
        self.result_label = tk.Label(right, text="---",
                                     font=("Arial", 36, "bold"), bg=PANEL_BG, fg="gray")
        self.result_label.pack(pady=(12, 4))
        self.score_label = tk.Label(right, text="score: ---",
                                    font=("Arial", 11), bg=PANEL_BG, fg="#888")
        self.score_label.pack()

        indicator_frame = tk.Frame(right, bg=PANEL_BG)
        indicator_frame.pack(pady=10)
        self.led = tk.Canvas(indicator_frame, width=40, height=40,
                             bg=PANEL_BG, highlightthickness=0)
        self.led.pack()
        self.led_circle = self.led.create_oval(5, 5, 35, 35, fill="gray", outline="")

        tk.Label(right, text="Log", font=("Arial", 9, "bold"),
                 bg=PANEL_BG, fg="#666").pack(pady=(10, 2))
        self.log = tk.Text(right, height=9, width=26, font=("Courier", 8),
                           bg=ACCENT, fg=WHITE, bd=0, state=tk.DISABLED)
        self.log.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        btn_row = tk.Frame(self.root, bg=BG)
        btn_row.pack(pady=10)

        self.btn = tk.Button(btn_row, text="▶  START",
                             font=("Arial", 12, "bold"), bg="#e94560", fg="white",
                             activebackground="#c73652", activeforeground="white",
                             relief=tk.FLAT, padx=24, pady=8, command=self.toggle)
        self.btn.pack(side=tk.LEFT, padx=8)

        self.fault_btn = tk.Button(btn_row, text="NORMAL  →  FAULT",
                                   font=("Arial", 12, "bold"), bg="#37474f", fg="white",
                                   activebackground="#546e7a", activeforeground="white",
                                   relief=tk.FLAT, padx=24, pady=8, command=self.toggle_fault)
        self.fault_btn.pack(side=tk.LEFT, padx=8)

    def _load_images(self):
        size = (300, 210)
        try:
            self.photo_normal = ImageTk.PhotoImage(Image.open(IMG_NORMAL).resize(size))
        except Exception:
            self.photo_normal = None
        try:
            self.photo_fault = ImageTk.PhotoImage(Image.open(IMG_FAULT).resize(size))
        except Exception:
            self.photo_fault = None
        if self.photo_normal:
            self.img_label.configure(image=self.photo_normal)

    def toggle(self):
        if not self.running:
            self.running = True
            self.btn.configure(text="■  STOP", bg="#555")
            threading.Thread(target=self._loop, daemon=True).start()
        else:
            self.running = False
            self.btn.configure(text="▶  START", bg="#e94560")

    def toggle_fault(self):
        self.force_fault = not self.force_fault
        if self.force_fault:
            self.fault_btn.configure(text="FAULT  →  NORMAL", bg="#b71c1c")
        else:
            self.fault_btn.configure(text="NORMAL  →  FAULT", bg="#37474f")

    def _loop(self):
        while self.running:
            if self.force_fault:
                f = random.choice(self.fault_files)
            else:
                f = random.choice(self.normal_files)

            df = pd.read_csv(f, header=None, names=["X", "Y", "Z"])
            features = {}
            for axis in ["X", "Y", "Z"]:
                sig = df[axis].values.astype(float)
                features.update(_time_features(sig, axis))
                features.update(_freq_features(sig, axis))

            X = pd.DataFrame([features])[list(features.keys())]
            X_scaled = self.scaler.transform(X)
            result = self.model.predict(X_scaled)[0]
            score  = float(self.model.decision_function(X_scaled)[0])
            label  = "NORMAL" if result == 1 else "FAULT"

            self.root.after(0, self._set_status, label, score, df)
            time.sleep(2.5)

    def _set_status(self, label, score, df=None):
        is_fault = (label == "FAULT")
        color = RED if is_fault else GREEN

        self.result_label.configure(text=label, fg=color)
        self.motor_status.configure(text=label, fg=color)
        self.score_label.configure(text=f"score: {score:+.4f}")
        self.led.itemconfig(self.led_circle, fill=RED if is_fault else GREEN)

        if is_fault and self.photo_fault:
            self.img_label.configure(image=self.photo_fault)
        elif not is_fault and self.photo_normal:
            self.img_label.configure(image=self.photo_normal)

        if df is not None:
            x_data = df["X"].values
            self.line_n.set_data(range(len(x_data)), x_data)
            r = max(abs(x_data).max() * 1.4, 0.05)
            self.ax.set_ylim(-r, r)
            self.ax.set_title(label, color=color, fontsize=11, fontweight="bold")
            self.waveform_canvas.draw()

        now = datetime.now().strftime("%H:%M:%S")
        entry = f"[{now}] {label:6s}  {score:+.3f}\n"
        self.log.configure(state=tk.NORMAL)
        self.log.insert("1.0", entry)
        self.log.configure(state=tk.DISABLED)


if __name__ == "__main__":
    root = tk.Tk()
    SimApp(root)
    root.mainloop()
