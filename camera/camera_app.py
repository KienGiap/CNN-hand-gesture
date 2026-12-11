#!/usr/bin/env python3
"""
Square Camera — macOS Camera App
Dựa theo pattern camera từ btn-noron.py (đã hoạt động).

Requirements:
    pip install opencv-python pillow

Usage:
    python3 camera_app.py
"""

import cv2
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk, ImageDraw
import os
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────
#  CẤU HÌNH — đổi đường dẫn lưu ảnh tại đây
# ─────────────────────────────────────────────
SAVE_FOLDER = os.path.expanduser("/Users/kiengiap/Embedded/Python/noron/dataset/V")
# ─────────────────────────────────────────────

PREVIEW_W    = 640
PREVIEW_H    = 480
SQUARE_SIDE  = 480           # crop square size (= height, centred horizontally)

CORNER_LEN   = 28
CORNER_W     = 3
ACCENT       = "#00E5FF"
BG           = "#0D0D0D"
PANEL        = "#141414"
TEXT         = "#E8E8E8"
MUTED        = "#555555"
DANGER       = "#FF4545"


class SquareCameraApp:
    def __init__(self, root: tk.Tk):
        self.root       = root
        self.photo_count = 0
        self.last_frame  = None   # raw BGR frame for saving

        Path(SAVE_FOLDER).mkdir(parents=True, exist_ok=True)

        # ── open camera (same as btn-noron.py) ──
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            print("ERROR: Could not open camera.")
            print("System Settings > Privacy & Security > Camera → allow Terminal/Python")
        else:
            self.camera.set(10, 200)

        self._build_ui()
        self._update_video()   # kick off loop

    # ── UI ────────────────────────────────────────────────────────────────────

    def _font(self, size, weight="normal"):
        for fam in ("SF Pro Display", "Helvetica Neue", "Arial"):
            try:
                return tkfont.Font(family=fam, size=size, weight=weight)
            except Exception:
                continue
        return tkfont.Font(size=size, weight=weight)

    def _build_ui(self):
        self.root.title("Square Camera")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        # header
        hdr = tk.Frame(self.root, bg=BG, pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="■  SQUARE CAMERA", font=self._font(14, "bold"),
                 bg=BG, fg="white", padx=20).pack(side="left")
        self.status_lbl = tk.Label(hdr, text="● Starting…",
                                   font=self._font(11), bg=BG, fg=MUTED, padx=20)
        self.status_lbl.pack(side="right")

        # ── video label (exact same pattern as btn-noron.py) ──
        video_frame = tk.Frame(self.root, width=PREVIEW_W, height=PREVIEW_H, bg="black")
        video_frame.pack(pady=0)
        video_frame.pack_propagate(False)

        self.video_label = tk.Label(video_frame, bg="black")
        self.video_label.pack()

        # flash overlay
        self.flash_overlay = tk.Frame(self.root, bg="white")

        # bottom bar
        bar = tk.Frame(self.root, bg=PANEL, pady=18)
        bar.pack(fill="x")
        bar.columnconfigure(0, weight=1)
        bar.columnconfigure(1, weight=1)
        bar.columnconfigure(2, weight=1)

        left = tk.Frame(bar, bg=PANEL)
        left.grid(row=0, column=0, sticky="w", padx=22)
        tk.Label(left, text="SAVED", font=self._font(8),
                 bg=PANEL, fg=MUTED).pack(anchor="w")
        self.count_lbl = tk.Label(left, text="0", font=self._font(26, "bold"),
                                  bg=PANEL, fg=TEXT)
        self.count_lbl.pack(anchor="w")

        self.btn = tk.Button(bar, text="◉", font=self._font(48),
                             bg=PANEL, fg="white",
                             activebackground=PANEL, activeforeground=ACCENT,
                             bd=0, highlightthickness=0, cursor="pointinghand",
                             command=self._capture)
        self.btn.grid(row=0, column=1)
        self.btn.bind("<Enter>", lambda e: self.btn.config(fg=ACCENT))
        self.btn.bind("<Leave>", lambda e: self.btn.config(fg="white"))

        right = tk.Frame(bar, bg=PANEL)
        right.grid(row=0, column=2, sticky="e", padx=22)
        tk.Label(right, text="FOLDER", font=self._font(8),
                 bg=PANEL, fg=MUTED).pack(anchor="e")
        short = SAVE_FOLDER.replace(os.path.expanduser("~"), "~")
        tk.Label(right, text=short, font=self._font(9),
                 bg=PANEL, fg=TEXT, wraplength=170, justify="right").pack(anchor="e")

        hint_frame = tk.Frame(self.root, bg=BG, pady=8)
        hint_frame.pack(fill="x")
        self.hint = tk.Label(hint_frame, text="Press ◉  or  Space  to capture",
                             font=self._font(10), bg=BG, fg=MUTED)
        self.hint.pack()

        self.root.bind("<space>",  lambda e: self._capture())
        self.root.bind("<Return>", lambda e: self._capture())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── camera loop — identical pattern to btn-noron.py ──────────────────────

    def _update_video(self):
        ret, frame = self.camera.read()

        if not ret or frame is None:
            # camera not ready yet, keep trying
            self.root.after(100, self._update_video)
            return

        # flip horizontally (mirror) — same as btn-noron.py
        frame = cv2.flip(frame, 1)
        self.last_frame = frame.copy()   # save raw BGR for capture

        # draw square frame guide on full preview
        h, w = frame.shape[:2]
        sq = SQUARE_SIDE
        x0 = (w - sq) // 2
        y0 = (h - sq) // 2
        annotated = frame.copy()
        self._draw_corners(annotated, x0, y0, sq)

        # ── convert to PhotoImage — exact same method as btn-noron.py ──
        cv2_im = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGBA)
        pil_im = Image.fromarray(cv2_im)
        img = ImageTk.PhotoImage(pil_im)

        self.video_label.config(image=img)
        self.video_label.image = img   # keep reference

        self.status_lbl.config(text="● Live", fg=ACCENT)

        # 1 ms — same as btn-noron.py
        self.root.after(1, self._update_video)

    def _draw_corners(self, frame, x0, y0, sq):
        """Draw cyan corner brackets showing the crop area."""
        c = CORNER_LEN
        w = CORNER_W
        color = (0, 229, 255)   # BGR cyan ≈ #00E5FF

        corners = [
            # top-left
            ((x0, y0 + c), (x0, y0), (x0 + c, y0)),
            # top-right
            ((x0 + sq - c, y0), (x0 + sq, y0), (x0 + sq, y0 + c)),
            # bottom-left
            ((x0, y0 + sq - c), (x0, y0 + sq), (x0 + c, y0 + sq)),
            # bottom-right
            ((x0 + sq - c, y0 + sq), (x0 + sq, y0 + sq), (x0 + sq, y0 + sq - c)),
        ]
        for pts in corners:
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], color, w)

        # centre dot
        cx, cy = x0 + sq // 2, y0 + sq // 2
        cv2.circle(frame, (cx, cy), 3, color, -1)

    # ── capture ───────────────────────────────────────────────────────────────

    def _capture(self):
        if self.last_frame is None:
            return

        frame = self.last_frame
        h, w = frame.shape[:2]
        sq = SQUARE_SIDE
        x0 = (w - sq) // 2
        y0 = (h - sq) // 2
        cropped = frame[y0:y0 + sq, x0:x0 + sq]

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SAVE_FOLDER, f"square_{ts}.jpg")
        cv2.imwrite(path, cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])

        self.photo_count += 1
        self.count_lbl.config(text=str(self.photo_count))
        self.hint.config(text=f"Saved  {os.path.basename(path)}", fg=ACCENT)
        self.root.after(3000, lambda: self.hint.config( # 
            text="Press ◉  or  Space  to capture", fg=MUTED))
        self._flash()

    def _flash(self):
        self.flash_overlay.place(x=0, y=0,
                                 width=self.root.winfo_width(),
                                 height=self.root.winfo_height())
        self.flash_overlay.lift()
        self.root.after(110, self.flash_overlay.place_forget)

    def _on_close(self):
        self.camera.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    SquareCameraApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
