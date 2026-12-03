"""Mode 2: a real terminal on the tiny display, typed on a USB keyboard.

It runs tmux session "debug", so you can also join the same terminal over SSH:
  tmux attach -t debug
"""
import fcntl
import glob
import os
import pty
import select
import shutil
import struct
import termios
import threading
import time

from PIL import Image, ImageDraw

from .render import H, INK, TEXT, W, font

COLS, ROWS, CW, LH = 53, 20, 6, 12
ANSI = {"black": (70, 74, 78), "red": (255, 106, 90), "green": (143, 214, 164), "brown": (245, 184, 61),
        "blue": (130, 170, 255), "magenta": (220, 150, 230), "cyan": (130, 215, 220), "white": TEXT}

PLAIN = {2: "1", 3: "2", 4: "3", 5: "4", 6: "5", 7: "6", 8: "7", 9: "8", 10: "9", 11: "0", 12: "-", 13: "=",
         26: "[", 27: "]", 39: ";", 40: "'", 41: "`", 43: "\\", 51: ",", 52: ".", 53: "/", 57: " "}
PLAIN.update(zip(range(16, 26), "qwertyuiop"))
PLAIN.update(zip(range(30, 39), "asdfghjkl"))
PLAIN.update(zip(range(44, 51), "zxcvbnm"))
SHIFT = dict(zip("1234567890-=[];'`\\,./", '!@#$%^&*()_+{}:"~|<>?'))
SPECIAL = {1: "\x1b", 14: "\x7f", 15: "\t", 28: "\r", 96: "\r", 103: "\x1b[A", 108: "\x1b[B", 106: "\x1b[C",
           105: "\x1b[D", 102: "\x1b[H", 107: "\x1b[F", 104: "\x1b[5~", 109: "\x1b[6~", 111: "\x1b[3~"}
EVENT = struct.Struct("llHHi")
EVIOCGRAB = 0x40044590


def key_text(code, shift, ctrl, caps):
    if code in SPECIAL:
        return SPECIAL[code]
    c = PLAIN.get(code)
    if c is None:
        return ""
    if ctrl and c.isalpha():
        return chr(ord(c) - 96)
    if c.isalpha():
        return c.upper() if shift != caps else c
    return SHIFT.get(c, c) if shift else c


class Terminal:
    def __init__(self, command=None):
        self.command = command or (["tmux", "new-session", "-A", "-s", "debug"] if shutil.which("tmux") else ["bash"])
        self.fd, self.screen, self.lock = None, None, threading.Lock()
        self.focused = False

    def start(self):
        import pyte
        self.screen = pyte.Screen(COLS, ROWS)
        self.stream = pyte.ByteStream(self.screen)
        pid, fd = pty.fork()
        if pid == 0:
            os.environ.update(TERM="linux", LANG="C.UTF-8")
            os.environ.pop("TMUX", None)
            os.chdir(os.path.expanduser("~"))
            os.execvp(self.command[0], self.command)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        self.fd, self.pid = fd, pid
        threading.Thread(target=self._read, args=(fd,), daemon=True).start()

    def _read(self, fd):
        while True:
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            if not data:
                os.close(fd)
                os.waitpid(self.pid, 0)
                self.fd = None                         # shell closed: a new one starts on next use
                return
            with self.lock:
                self.stream.feed(data)

    def write(self, text):
        if self.fd is not None and text:
            os.write(self.fd, text.encode())

    def focus(self, on):
        if on and not self.focused:
            threading.Thread(target=self._keyboard, daemon=True).start()
        self.focused = on

    def _keyboard(self):
        """Keys go to this terminal only while it is on screen."""
        time.sleep(0.05)
        open_, shift, ctrl, caps, last_scan = {}, False, False, False, 0
        try:
            while self.focused:
                if time.monotonic() - last_scan > 2:   # also finds a keyboard plugged in later
                    last_scan = time.monotonic()
                    for p in glob.glob("/dev/input/by-path/*-event-kbd"):
                        real = os.path.realpath(p)
                        if real not in open_:
                            try:
                                f = os.open(real, os.O_RDONLY | os.O_NONBLOCK)
                                fcntl.ioctl(f, EVIOCGRAB, 1)
                                open_[real] = f
                            except OSError:
                                pass
                for f in select.select(list(open_.values()), [], [], 0.2)[0]:
                    try:
                        data = os.read(f, EVENT.size * 64)
                    except OSError:
                        os.close(f)
                        open_ = {k: v for k, v in open_.items() if v != f}
                        continue
                    for _, _, kind, code, val in EVENT.iter_unpack(data):
                        if kind != 1:
                            continue
                        if code in (42, 54):
                            shift = val > 0
                        elif code in (29, 97):
                            ctrl = val > 0
                        elif code == 58 and val == 1:
                            caps = not caps
                        elif val:
                            self.write(key_text(code, shift, ctrl, caps))
        finally:
            for f in open_.values():
                os.close(f)

    def image(self):
        if self.fd is None:
            self.start()
            time.sleep(0.2)
        im = Image.new("RGB", (W, H), INK)
        d = ImageDraw.Draw(im)
        f = font("IBMPlexMono-Regular.ttf", 10)
        with self.lock:
            for y in range(ROWS):
                line = self.screen.buffer[y]
                for x in range(COLS):
                    ch = line[x]
                    fg = ANSI.get(ch.fg, TEXT)
                    bg = ANSI.get(ch.bg)
                    if ch.reverse:
                        fg, bg = bg or INK, fg
                    if bg:
                        d.rectangle([1 + x * CW, y * LH, x * CW + CW, y * LH + LH - 1], fill=bg)
                    if ch.data.strip():
                        d.text((1 + x * CW, y * LH - 1), ch.data, font=f, fill=fg)
            if not self.screen.cursor.hidden:
                cx, cy = min(self.screen.cursor.x, COLS - 1), self.screen.cursor.y
                d.rectangle([1 + cx * CW, cy * LH + LH - 2, cx * CW + CW, cy * LH + LH - 1], fill=TEXT)
        return im
