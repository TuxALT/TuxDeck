#!/usr/bin/env python3
"""LinuxDJ: two-deck DJ player for the Numark Mixtrack Pro 3.

Setup (Debian/Ubuntu/Mint):
  sudo apt install ffmpeg python3-tk python3-venv libportaudio2
  python3 -m venv ~/djenv
  ~/djenv/bin/pip install numpy scipy sounddevice mido python-rtmidi
Run:
  ~/djenv/bin/python linuxdj.py
First run with the controller plugged in asks you to move each control once.
MP4 files play their audio track only.
"""
import json, queue, subprocess, sys, threading, time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import mido
import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt

SR, BLOCK = 44100, 512
PITCH_RANGE = 0.08      # +/- 8 percent
SCRATCH = 300           # samples per jog tick; raise for faster scratching
MAPFILE = Path.home() / ".linuxdj_mixtrack.json"
LOW = butter(2, 250, "lowpass", fs=SR, output="sos")
HIGH = butter(2, 2500, "highpass", fs=SR, output="sos")
LIBFILE = Path.home() / ".linuxdj_library.json"
BG, PANEL, BTN, FG = "#101218", "#1a1d27", "#2a2f40", "#e6e8ef"
COLORS = ("#27c4f5", "#ff4f8b")
lock = threading.Lock()


def decode(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2",
           "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def find_bpm(a):
    hop = 512
    x = np.abs(a[:SR * 90, 0])
    env = x[:len(x) // hop * hop].reshape(-1, hop).mean(1)
    on = np.maximum(np.diff(env), 0)
    if len(on) < 400:
        return 0.0
    on = on - on.mean()
    bpms = np.arange(80, 175, 0.1)
    lags = 60 * SR / hop / bpms
    t = np.arange(len(on))
    score = [np.dot(on[int(l) + 1:], np.interp(t[int(l) + 1:] - l, t, on))
             for l in lags]
    return float(bpms[int(np.argmax(score))])


class Deck:
    def __init__(self):
        self.audio = np.zeros((2, 2), np.float32)
        self.name, self.bpm, self.peaks = "(empty)", 0.0, None
        self.vol, self.rate = 1.0, 1.0
        self.eq = {"low": 1.0, "mid": 1.0, "high": 1.0}
        self.pfl = False
        self.reset()

    def reset(self):
        self.pos, self.cue, self.playing, self.preview = 0.0, 0.0, False, False
        self.hot = [None] * 4
        self.loop_in = self.loop_out = None
        self.touch, self.jog, self.bend = False, 0.0, 0.0
        self.zl = np.zeros((LOW.shape[0], 2, 2))
        self.zh = np.zeros((HIGH.shape[0], 2, 2))

    def render(self, n):
        if self.touch:                      # scratching
            move = self.jog * 0.4
            self.jog -= move
        elif self.playing:
            move = n * max(0.0, self.rate + self.bend)
            self.bend *= 0.85
        else:
            move = 0.0
        if abs(move) < 1:
            return np.zeros((n, 2))
        idx = self.pos + np.arange(n) * (move / n)
        end = self.pos + move
        a, b = self.loop_in, self.loop_out
        if b is not None and self.pos < b and move > 0:
            idx = np.where(idx >= b, a + (idx - a) % (b - a), idx)
            if end >= b:
                end = a + (end - a) % (b - a)
        last = len(self.audio) - 1
        self.pos = min(max(end, 0.0), float(last))
        if self.pos >= last:
            self.playing = False
        idx = np.clip(idx, 0, last - 1)
        i = idx.astype(np.int64)
        f = (idx - i)[:, None]
        x = self.audio[i] * (1 - f) + self.audio[i + 1] * f
        lo, self.zl = sosfilt(LOW, x, axis=0, zi=self.zl)
        hi, self.zh = sosfilt(HIGH, x, axis=0, zi=self.zh)
        e = self.eq
        return lo * e["low"] + hi * e["high"] + (x - lo - hi) * e["mid"]


class App:
    def __init__(self, root, folder):
        self.root = root
        self.decks = [Deck(), Deck()]
        self.xf, self.cue_mix = 0.5, 0.0
        self.q = queue.Queue()
        self.held, self.learning = {}, None
        self.lib = json.loads(LIBFILE.read_text()) if LIBFILE.exists() else {}
        self.todo, self.done = queue.Queue(), queue.Queue()
        self.pending, self.frame = 0, 0
        self.build_ui()
        self.open_audio()
        self.open_midi()
        self.refresh()
        threading.Thread(target=self.importer, daemon=True).start()
        if folder:
            self.import_songs(Path(folder).expanduser().rglob("*"))
        self.tick()

    # ---------- audio ----------
    def open_audio(self):
        dev, ch = None, 2
        for i, d in enumerate(sd.query_devices()):
            if "mixtrack" in d["name"].lower() and d["max_output_channels"] >= 4:
                dev, ch = i, 4
                break

        def callback(out, n, t, status):
            out.fill(0)
            with lock:
                sig = [d.render(n) for d in self.decks]
                gains = (min(1, 2 * (1 - self.xf)), min(1, 2 * self.xf))
                master = sum(s * d.vol * g
                             for s, d, g in zip(sig, self.decks, gains))
                out[:, :2] = np.clip(master, -1, 1)
                if out.shape[1] == 4:
                    cue = sum((s for s, d in zip(sig, self.decks) if d.pfl),
                              np.zeros((n, 2)))
                    mix = cue * (1 - self.cue_mix) + master * self.cue_mix
                    out[:, 2:] = np.clip(mix, -1, 1)

        self.stream = sd.OutputStream(samplerate=SR, blocksize=BLOCK, device=dev,
                                      channels=ch, dtype="float32",
                                      callback=callback)
        self.stream.start()
        self.audio_info = ("Mixtrack 4-channel audio" if ch == 4 else
                           "default audio (no headphone cue)")

    # ---------- MIDI ----------
    def open_midi(self):
        self.map = json.loads(MAPFILE.read_text()) if MAPFILE.exists() else {}
        name = next((n for n in mido.get_input_names()
                     if "mixtrack" in n.lower()), None)
        if name:
            self.port = mido.open_input(name, callback=self.q.put)
            self.info.config(text=f"Controller connected; {self.audio_info}")
            if not self.map:
                self.start_learn()
        else:
            self.info.config(text=f"No Mixtrack found; {self.audio_info}")

    def start_learn(self):
        steps = [("xfader", "cc", "Move the CROSSFADER"),
                 ("browse", "cc", "Turn the BROWSE knob"),
                 ("cue_mix", "cc", "Turn the CUE MIX knob")]
        for i, s in enumerate(("LEFT", "RIGHT")):
            for key, kind, text in (
                    ("play", "note", "Press PLAY"), ("cue", "note", "Press CUE"),
                    ("sync", "note", "Press SYNC"),
                    ("pfl", "note", "Press headphone CUE"),
                    ("load", "note", "Press LOAD"),
                    ("vol", "cc", "Move the VOLUME fader"),
                    ("pitch", "cc", "Move the PITCH fader"),
                    ("high", "cc", "Turn HIGH EQ"), ("mid", "cc", "Turn MID EQ"),
                    ("low", "cc", "Turn LOW/BASS EQ"),
                    ("touch", "note", "Touch the TOP of the jog wheel"),
                    ("jog", "cc", "Turn the jog wheel"),
                    ("hot0", "note", "Press hot cue PAD 1"),
                    ("hot1", "note", "Press hot cue PAD 2"),
                    ("hot2", "note", "Press hot cue PAD 3"),
                    ("hot3", "note", "Press hot cue PAD 4"),
                    ("loopin", "note", "Press LOOP IN"),
                    ("loopout", "note", "Press LOOP OUT"),
                    ("loopoff", "note", "Press RELOOP/EXIT")):
                steps.append((f"{i}.{key}", kind, f"{s} deck: {text}"))
        self.map, self.learning = {}, steps
        self.seen, self.since = [], 0
        self.ready = time.time() + 1
        self.prompt()

    def prompt(self):
        if self.learning:
            self.info.config(text=self.learning[0][2] + "   (Esc = skip)")
        else:
            MAPFILE.write_text(json.dumps(self.map))
            self.info.config(text="Mapping saved. Ready.")

    def next_step(self):
        if self.learning:
            self.learning.pop(0)
            self.seen, self.ready = [], time.time() + 0.8
            self.prompt()

    @staticmethod
    def ident(m):
        if m.type in ("note_on", "note_off"):
            return f"note:{m.channel}:{m.note}"
        if m.type == "control_change":
            return f"cc:{m.channel}:{m.control}"
        if m.type == "pitchwheel":
            return f"pw:{m.channel}:0"
        return None

    def learn(self, m):
        key, kind, _ = self.learning[0]
        ident = self.ident(m)
        if not ident or time.time() < self.ready or ident in self.map.values():
            return
        if kind == "note" and m.type == "note_on" and m.velocity:
            self.map[key] = ident
            self.next_step()
        elif kind == "cc" and m.type in ("control_change", "pitchwheel"):
            if not self.seen:
                self.since = time.time()
            self.seen.append(ident)

    def finish_cc(self):
        # most frequent message wins; ties go to the lower CC (the coarse byte)
        best = min(set(self.seen), key=lambda s: (
            -self.seen.count(s), int(s.split(":")[2])))
        self.map[self.learning[0][0]] = best
        self.next_step()

    def handle(self, m):
        ident = self.ident(m)
        key = next((k for k, v in self.map.items() if v == ident), None)
        if not key:
            return
        down = m.type == "note_on" and m.velocity > 0
        if m.type == "control_change":
            val = m.value / 127
            step = m.value if m.value < 64 else m.value - 128
        elif m.type == "pitchwheel":
            val, step = (m.pitch + 8192) / 16383, 0
        else:
            val, step = 0, 0
        if key == "xfader":
            self.xf = val
        elif key == "cue_mix":
            self.cue_mix = val
        elif key == "browse":
            self.select(1 if step > 0 else -1)
        else:
            i, name = key.split(".")
            self.control(int(i), name, down, val, step)

    def control(self, i, name, down, val, step):
        d, other = self.decks[i], self.decks[1 - i]
        if name == "load":
            if down:
                self.load(i)
            return
        with lock:
            if name == "vol":
                d.vol = val
            elif name == "pitch":   # fader down = faster
                d.rate = 1 + (0.5 - val) * 2 * PITCH_RANGE
            elif name in d.eq:
                d.eq[name] = val * 2
            elif name == "touch":
                d.touch, d.jog = down, 0.0
            elif name == "jog":
                if d.touch:
                    d.jog += step * SCRATCH
                elif d.playing:
                    d.bend = max(-0.1, min(0.1, d.bend + step * 0.005))
                else:
                    d.pos = max(0, min(len(d.audio) - 1, d.pos + step * SCRATCH))
            elif name == "cue":
                self.cue_button(d, down)
            elif name.startswith("hot"):
                self.hot_button(d, int(name[3]), down, (i, name))
            elif not down:
                return
            elif name == "play":
                d.playing = not d.playing or d.preview
                d.preview = False
            elif name == "pfl":
                d.pfl = not d.pfl
            elif name == "sync" and d.bpm and other.bpm:
                target = other.bpm * other.rate
                d.rate = min((target * k / d.bpm for k in (0.5, 1, 2)),
                             key=lambda r: abs(r - 1))
            elif name == "loopin":
                d.loop_in, d.loop_out = d.pos, None
            elif name == "loopout":
                if d.loop_in is not None and d.pos > d.loop_in + BLOCK * 4:
                    d.loop_out, d.pos = d.pos, d.loop_in
            elif name == "loopoff":
                d.loop_in = d.loop_out = None

    def cue_button(self, d, down):
        if not down:
            if d.preview:
                d.playing, d.preview, d.pos = False, False, d.cue
        elif d.playing and not d.preview:
            d.playing, d.pos = False, d.cue
        elif abs(d.pos - d.cue) < BLOCK:
            d.playing = d.preview = True
        else:
            d.cue = d.pos

    def hot_button(self, d, n, down, tag):
        """Tap: set or jump. Hold one second, then release: delete."""
        if down:
            self.held[tag] = time.time()
            if d.hot[n] is None:
                d.hot[n] = d.pos
                self.held.pop(tag)
            else:
                d.pos = d.hot[n]
        elif time.time() - self.held.pop(tag, time.time()) > 1:
            d.hot[n] = None

    # ---------- library and UI ----------
    def build_ui(self):
        r = self.root
        r.title("LinuxDJ")
        r.geometry("1100x720")
        r.configure(bg=BG)
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                     foreground=FG, rowheight=26, borderwidth=0)
        st.configure("Treeview.Heading", background=BTN, foreground=FG)
        st.map("Treeview", background=[("selected", "#3b4261")])
        self.info = tk.Label(r, bg=BG, fg=FG, font=("sans", 12))
        self.info.pack(pady=6)
        top = tk.Frame(r, bg=BG)
        top.pack(fill="x")
        top.columnconfigure((0, 1), weight=1, uniform="deck")
        self.ui = []
        for i, color in enumerate(COLORS):
            f = tk.Frame(top, bg=PANEL, padx=10, pady=8,
                         highlightthickness=2, highlightbackground=color)
            f.grid(row=0, column=i, sticky="nsew", padx=6)
            title = tk.Label(f, bg=PANEL, fg=color, font=("sans", 13, "bold"),
                             anchor="w", width=20)
            title.pack(fill="x")
            stats = tk.Label(f, bg=PANEL, fg=FG, font=("monospace", 12), anchor="w")
            stats.pack(fill="x")
            wave = tk.Canvas(f, height=90, width=200, bg="#0b0d12", highlightthickness=0)
            wave.pack(fill="x", pady=6)
            wave.bind("<Button-1>", lambda e, i=i: self.seek(i, e))
            row = tk.Frame(f, bg=PANEL)
            row.pack(fill="x")
            btns = {}
            for key, text in (("play", "▶ PLAY"), ("cue", "CUE"),
                              ("sync", "SYNC"), ("pfl", "🎧")):
                b = self.button(row, text)
                b.bind("<ButtonPress-1>", lambda e, i=i, k=key: self.control(i, k, True, 0, 0))
                b.bind("<ButtonRelease-1>", lambda e, i=i, k=key: self.control(i, k, False, 0, 0))
                btns[key] = b
            vol = self.slider(row, lambda v, i=i: setattr(self.decks[i], "vol", float(v)))
            vol.set(1)
            vol.pack(side="right")
            tk.Label(row, text="VOL", bg=PANEL, fg=FG).pack(side="right")
            self.ui.append((title, stats, wave, btns, vol))
        self.xfader = self.slider(r, lambda v: setattr(self, "xf", float(v)), 320)
        self.xfader.set(0.5)
        self.xfader.pack(pady=6)

        bar = tk.Frame(r, bg=BG)
        bar.pack(fill="x", padx=6)
        for text, cmd in (("+ Songs", self.add_files), ("+ Folder", self.add_folder),
                          ("Remove", self.remove), ("Load A", lambda: self.load(0)),
                          ("Load B", lambda: self.load(1)),
                          ("Map controller", self.start_learn)):
            self.button(bar, text, cmd)
        self.search = tk.StringVar()
        tk.Entry(bar, textvariable=self.search, bg=PANEL, fg=FG,
                 insertbackground=FG, relief="flat").pack(side="right", ipady=4)
        tk.Label(bar, text="Search", bg=BG, fg=FG).pack(side="right", padx=6)
        self.tree = ttk.Treeview(r, columns=("bpm", "len"), selectmode="browse")
        for col, text, width in (("#0", "Title", 700), ("bpm", "BPM", 80),
                                 ("len", "Length", 80)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, stretch=col == "#0")
        self.tree.pack(expand=True, fill="both", padx=6, pady=6)
        self.search.trace_add("write", lambda *a: self.refresh())
        r.bind("<Escape>", lambda e: self.next_step())

    def button(self, parent, text, cmd=None):
        b = tk.Button(parent, text=text, command=cmd, bg=BTN, fg=FG, relief="flat",
                      activebackground="#3b4261", activeforeground=FG, padx=10)
        b.pack(side="left", padx=3)
        return b

    def slider(self, parent, cmd, length=110):
        return tk.Scale(parent, from_=0, to=1, resolution=0.01, orient="horizontal",
                        showvalue=False, length=length, command=cmd, bg=BTN,
                        troughcolor="#0b0d12", highlightthickness=0, relief="flat")

    def refresh(self):
        keep = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        word = self.search.get().lower()
        for p in sorted(self.lib, key=lambda p: Path(p).name.lower()):
            if word in Path(p).name.lower():
                x = self.lib[p]
                m, sec = divmod(int(x["dur"]), 60)
                self.tree.insert("", "end", iid=p, text=Path(p).stem,
                                 values=(f"{x['bpm']:.1f}", f"{m}:{sec:02d}"))
        rows = self.tree.get_children()
        if rows:
            self.tree.selection_set(keep[0] if keep and keep[0] in rows else rows[0])

    def select(self, step):
        rows = self.tree.get_children()
        if not rows:
            return
        cur = self.tree.selection()
        n = rows.index(cur[0]) + step if cur else 0
        row = rows[max(0, min(len(rows) - 1, n))]
        self.tree.selection_set(row)
        self.tree.see(row)

    def add_files(self):
        self.import_songs(filedialog.askopenfilenames(
            filetypes=[("Music", "*.mp3 *.mp4 *.MP3 *.MP4")]))

    def add_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.import_songs(Path(folder).rglob("*"))

    def import_songs(self, paths):
        for p in paths:
            p = Path(p).expanduser().resolve()
            if p.suffix.lower() in (".mp3", ".mp4") and str(p) not in self.lib:
                self.todo.put(str(p))
                self.pending += 1

    def importer(self):
        while True:
            path = self.todo.get()
            try:
                a = decode(path)
                self.done.put((path, {"bpm": find_bpm(a), "dur": len(a) / SR}))
            except Exception:
                self.done.put((path, None))

    def save_lib(self):
        LIBFILE.write_text(json.dumps(self.lib))

    def remove(self):
        for p in self.tree.selection():
            self.lib.pop(p, None)
        self.save_lib()
        self.refresh()

    def load(self, i):
        cur = self.tree.selection()
        d = self.decks[i]
        if not cur or d.playing:    # never replace a playing track
            return
        path, bpm = cur[0], self.lib[cur[0]]["bpm"]
        d.name = "Loading..."

        def work():
            try:
                audio = decode(path)
                parts = np.array_split(np.abs(audio[:, 0]), 500)
                peaks = np.array([p.max(initial=0) for p in parts])
            except Exception:
                d.name = "Load failed (file moved or damaged?)"
                return
            with lock:
                d.audio, d.name, d.bpm = audio, Path(path).stem, bpm
                d.peaks = peaks
                d.reset()

        threading.Thread(target=work, daemon=True).start()

    def seek(self, i, event):
        d = self.decks[i]
        with lock:
            d.pos = max(0, min(1, event.x / event.widget.winfo_width())) * (len(d.audio) - 1)

    def draw(self, d, c, color):
        w, h = c.winfo_width(), 90
        c.delete("all")
        if d.peaks is None:
            c.create_text(w / 2, h / 2, text="Select a song, then Load", fill="#667")
            return
        total = len(d.audio)
        x_of = lambda s: s / total * w
        if d.loop_out is not None:
            c.create_rectangle(x_of(d.loop_in), 0, x_of(d.loop_out), h, fill="#2d4a2d", width=0)
        for k in range(0, w, 3):
            amp = d.peaks[k * len(d.peaks) // w] * (h / 2 - 4)
            c.create_line(k, h / 2 - amp, k, h / 2 + amp + 1, width=2,
                          fill=color if k < x_of(d.pos) else "#4a5068")
        for n, s in enumerate(d.hot):
            if s is not None:
                c.create_text(x_of(s), 8, text=str(n + 1), fill="#ffd54a")
        for s, col in ((d.cue, "#ff9e3d"), (d.pos, "white")):
            c.create_line(x_of(s), 0, x_of(s), h, fill=col, width=2)

    def tick(self):
        while not self.q.empty():
            m = self.q.get()
            (self.learn if self.learning else self.handle)(m)
        if self.learning and self.seen and time.time() - self.since > 0.6:
            self.finish_cc()
        if not self.done.empty():
            while not self.done.empty():
                path, info = self.done.get()
                self.pending -= 1
                if info:
                    self.lib[path] = info
            self.save_lib()
            self.refresh()
            if not self.learning:
                self.info.config(text=f"Importing, {self.pending} left" if self.pending
                                 else "Import finished")
        self.frame += 1
        if self.frame % 3 == 0:
            self.xfader.set(self.xf)
            for d, color, (title, stats, wave, btns, vol) in zip(self.decks, COLORS, self.ui):
                left = max(0, len(d.audio) - d.pos) / SR
                title.config(text=d.name[:40])
                stats.config(text=f"{d.bpm * d.rate:6.1f} BPM  {(d.rate - 1) * 100:+.1f}%  "
                                  f"-{int(left // 60)}:{int(left % 60):02d}")
                btns["play"].config(bg=color if d.playing else BTN)
                btns["pfl"].config(bg=color if d.pfl else BTN)
                vol.set(d.vol)
                self.draw(d, wave, color)
        self.root.after(15, self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()
