import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"  # cegah layar hitam di MSMF

import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_selfie = mp.solutions.selfie_segmentation

# ------------------------------------------------------------ pengaturan ---
DISPLAY_WIDTH = 700     # ukuran jendela (coba 1280 kalau mau lebih besar)
PROCESS_WIDTH = 640     # lebar gambar untuk deteksi tangan (makin kecil makin ringan)
MODEL_COMPLEXITY = 1    # 1 = lebih akurat untuk 2 tangan, 0 = lebih ringan
HOLD_TIME = 0.10        # efek tetap aktif sebentar setelah gestur hilang
WIN = "Hand Effects"

# --- pengaturan efek love (ubah di sini kalau mau lebih ramai / sepi) ---
HEART_SPAWN_EVERY = 2   # hati muncul tiap N frame (makin besar = makin jarang)
HEART_MAX_PARTICLES = 70  # batas total partikel love di layar

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]
FINGER_NAMES = ["Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"]

# ---------------------------------------------------------------- kamera ---
BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("AUTO", cv2.CAP_ANY)]
FORMATS = [None, "MJPG", "YUY2"]
SIZES = [(640, 480), (1280, 720), (1920, 1080)]
MAX_INDEX = 6  # cek kamera index 0 sampai 5


def open_cam(index, b, f, s):
    """Buka kamera sesuai pilihan. Return cap atau None."""
    cap = cv2.VideoCapture(index, BACKENDS[b][1])
    if not cap.isOpened():
        cap.release()
        return None
    fourcc = FORMATS[f]
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZES[s][0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZES[s][1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # kurangi antrean frame
    return cap


def cfg_text(cfg):
    index, b, f, s = cfg
    fmt = FORMATS[f] or "default"
    return f"Kamera {index} | {BACKENDS[b][0]} | {fmt} | {SIZES[s][0]}x{SIZES[s][1]}"


def select_camera(current=None):
    """
    Jendela pilih kamera dengan preview langsung.
      n / p = kamera berikutnya / sebelumnya
      b     = ganti backend (MSMF / DSHOW / AUTO)
      f     = ganti format (default / MJPG / YUY2)
      r     = ganti resolusi
      ENTER = pakai kamera ini
      q     = keluar
    Return (cap, cfg) atau (None, None).
    """
    index, b, f, s = current if current else (0, 0, 0, 0)
    win = "Pilih Kamera"
    cap = None
    need_open = True

    while True:
        if need_open:
            if cap is not None:
                cap.release()
            cap = open_cam(index, b, f, s)
            need_open = False

        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None

        if frame is None:
            view = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(view, "Tidak ada gambar dari pengaturan ini",
                        (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            view = frame.copy()
            if view.shape[1] > 960:
                nh = int(view.shape[0] * 960 / view.shape[1])
                view = cv2.resize(view, (960, nh))

        vh, vw = view.shape[:2]
        cv2.rectangle(view, (0, 0), (vw, 62), (0, 0, 0), -1)
        cv2.putText(view, cfg_text((index, b, f, s)), (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(view, "n/p=kamera  b=backend  f=format  r=resolusi  ENTER=pakai  q=keluar",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, view)

        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            key = ord("q")

        if key in (13, 32):  # ENTER / SPASI
            if cap is not None and frame is not None:
                cv2.destroyWindow(win)
                cv2.waitKey(1)
                return cap, (index, b, f, s)
        elif key == ord("q"):
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            return None, None
        elif key == ord("n"):
            index = (index + 1) % MAX_INDEX
            need_open = True
        elif key == ord("p"):
            index = (index - 1) % MAX_INDEX
            need_open = True
        elif key == ord("b"):
            b = (b + 1) % len(BACKENDS)
            need_open = True
        elif key == ord("f"):
            f = (f + 1) % len(FORMATS)
            need_open = True
        elif key == ord("r"):
            s = (s + 1) % len(SIZES)
            need_open = True


# ---------------------------------------------------------------- deteksi ---
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_size(lm):
    return dist(lm[0], lm[9]) + 1e-6


def fingers_up(lm):
    """List 5 boolean: [jempol, telunjuk, tengah, manis, kelingking]."""
    up = [dist(lm[4], lm[17]) > dist(lm[3], lm[17])]
    for tip, pip in zip(TIPS[1:], PIPS[1:]):
        up.append(dist(lm[tip], lm[0]) > dist(lm[pip], lm[0]))
    return up


def is_thumb_down(lm, up):
    """Jempol ke bawah, 4 jari lain menekuk, jempol tidak menempel telunjuk."""
    size = hand_size(lm)
    others_folded = not any(up[1:])
    pointing_down = lm[4].y > lm[3].y > lm[2].y
    below_knuckle = lm[4].y > lm[5].y + 0.35 * size
    vertical = abs(lm[4].y - lm[2].y) > 1.0 * abs(lm[4].x - lm[2].x)
    not_touching_index = dist(lm[4], lm[8]) > 0.5 * size
    return (others_folded and pointing_down and below_knuckle
            and vertical and not_touching_index)


def is_finger_heart(lm, up):
    """Jempol & telunjuk saling menyentuh, 3 jari lain menekuk."""
    close = dist(lm[4], lm[8]) < 0.45 * hand_size(lm)
    return close and not (up[2] or up[3] or up[4])


def is_rock(lm, up):
    return up[1] and up[4] and not up[2] and not up[3]


def two_hand_heart(hands):
    """Dua tangan membentuk hati: ujung jempol & telunjuk saling bertemu."""
    if len(hands) < 2:
        return None
    a, b = hands[0], hands[1]
    ref = (hand_size(a) + hand_size(b)) / 2
    if dist(a[4], b[4]) < 0.8 * ref and dist(a[8], b[8]) < 0.8 * ref:
        cx = (a[4].x + b[4].x + a[8].x + b[8].x) / 4
        cy = (a[4].y + b[4].y + a[8].y + b[8].y) / 4
        return cx, cy
    return None


# ------------------------------------------------------- efek: love imut ---
_t = np.linspace(0, 2 * math.pi, 48)
HEART_UNIT = np.stack([
    16 * np.sin(_t) ** 3,
    -(13 * np.cos(_t) - 5 * np.cos(2 * _t) - 2 * np.cos(3 * _t) - np.cos(4 * _t)),
], axis=1) / 16.0

# (warna isi, warna garis tepi) dalam BGR - nuansa merah
PALETTE = [
    ((35, 30, 240), (15, 10, 165)),   # merah terang
    ((45, 25, 215), (20, 10, 145)),   # merah crimson
    ((40, 45, 255), (15, 18, 180)),   # merah menyala
    ((60, 25, 225), (30, 10, 150)),   # merah ruby
    ((30, 20, 200), (12, 8, 130)),    # merah tua
]
DARK = (40, 15, 30)


def draw_cute_heart(img, cx, cy, size, fill, outline, face=True):
    if size < 2:
        return
    pts = (HEART_UNIT * size + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, outline, max(1, int(size / 9)), cv2.LINE_AA)
    # kilau di kiri atas
    cv2.ellipse(img, (int(cx - size * 0.5), int(cy - size * 0.35)),
                (max(1, int(size * 0.2)), max(1, int(size * 0.11))),
                -35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    if face and size >= 15:
        eye_r = max(1, int(size * 0.09))
        ey = int(cy + size * 0.08)
        for sx in (-1, 1):
            # pipi merona
            cv2.circle(img, (int(cx + sx * size * 0.55), int(cy + size * 0.30)),
                       max(1, int(size * 0.11)), (160, 155, 255), -1, cv2.LINE_AA)
            # mata
            ex = int(cx + sx * size * 0.32)
            cv2.circle(img, (ex, ey), eye_r, DARK, -1, cv2.LINE_AA)
            if size >= 24:
                cv2.circle(img, (ex - eye_r // 3, ey - eye_r // 3),
                           max(1, eye_r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        # senyum
        cv2.ellipse(img, (int(cx), int(cy + size * 0.28)),
                    (max(1, int(size * 0.10)), max(1, int(size * 0.07))),
                    0, 0, 180, DARK, max(1, int(size / 18)), cv2.LINE_AA)


def draw_sparkle(img, cx, cy, s, color):
    k = 0.28
    pts = np.array([[cx, cy - s], [cx + s * k, cy - s * k], [cx + s, cy],
                    [cx + s * k, cy + s * k], [cx, cy + s], [cx - s * k, cy + s * k],
                    [cx - s, cy], [cx - s * k, cy - s * k]]).astype(np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


class Hearts:
    def __init__(self):
        self.particles = []

    def spawn(self, cx, cy, count, scale):
        for _ in range(count):
            fill, outline = random.choice(PALETTE)
            self.particles.append({
                "kind": "heart" if random.random() < 0.7 else "spark",
                "x": cx + random.uniform(-60, 60) * scale,
                "y": cy + random.uniform(-60, 60) * scale,
                "vx": random.uniform(-1.2, 1.2) * scale,
                "vy": random.uniform(-4, -2) * scale,
                "size": random.uniform(8, 20) * scale,   # sedang (awal 9-24)
                "life": random.randint(30, 60),          # sedang (awal 40-80)
                "phase": random.uniform(0, 6.28),
                "fill": fill,
                "outline": outline,
            })

    def update_draw(self, frame, big_points, scale, now):
        alive = []
        for p in self.particles:
            p["x"] += p["vx"] + math.sin(p["phase"]) * 1.2 * scale
            p["y"] += p["vy"]
            p["phase"] += 0.2
            p["life"] -= 1
            if p["life"] > 0:
                s = p["size"] * min(1.0, p["life"] / 20)
                if p["kind"] == "heart":
                    draw_cute_heart(frame, p["x"], p["y"], s, p["fill"], p["outline"])
                else:
                    twinkle = 0.6 + 0.4 * math.sin(p["phase"] * 2)
                    color = (255, 255, 255) if int(p["phase"]) % 2 == 0 else (180, 220, 255)
                    draw_sparkle(frame, p["x"], p["y"], s * 0.9 * twinkle, color)
                alive.append(p)
        self.particles = alive

        # hati besar berdenyut di atas tangan
        for (bx, by) in big_points:
            pulse = 1 + 0.12 * math.sin(now * 9)
            size = 28 * scale * pulse               # sedang (awal 34)
            cy = by - 65 * scale                    # sedang (awal 75)
            draw_cute_heart(frame, bx, cy, size, (35, 30, 240), (15, 10, 165))
            for k in range(2):                      # sebelumnya 3
                a = now * 3 + k * 3.14
                draw_sparkle(frame, bx + math.cos(a) * 55 * scale,
                             cy + math.sin(a) * 45 * scale, 7 * scale, (255, 255, 255))


# ------------------------------------------------- efek: hujan + petir ------
class Rain:
    def __init__(self):
        self.drops = []     # [x, y, speed, length, layer]
        self.splashes = []  # [x, y, age, max_age]
        self.intensity = 0.0
        self.next_bolt = 0.0
        self.bolt = None
        self.bolt_time = -10.0
        self.was_active = False

    @staticmethod
    def jagged(x, y, steps, step_h, spread, drift=0):
        pts = [(int(x), int(y))]
        for _ in range(steps):
            x += random.randint(-spread, spread) + drift
            y += random.randint(int(step_h * 0.6), int(step_h * 1.2))
            pts.append((int(x), int(y)))
        return pts

    def make_bolt(self, w, h):
        main = self.jagged(random.randint(int(w * 0.12), int(w * 0.88)), 0,
                           random.randint(7, 10), h / 9, max(2, int(w * 0.045)))
        paths = [main]
        for _ in range(3):
            i = random.randint(2, len(main) - 2)
            bx, by = main[i]
            paths.append(self.jagged(bx, by, random.randint(2, 4), h / 13,
                                     max(2, int(w * 0.035)),
                                     random.choice([-1, 1]) * int(w * 0.03)))
        return paths

    def update_draw(self, frame, active, power, now):
        h, w = frame.shape[:2]
        S = w / 640.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * 0.10
        I = self.intensity

        # arah angin halus (miring alami seperti hujan nyata)
        wind = (-3.2 + math.sin(now * 0.7) * 1.1) * S

        if active:
            if not self.was_active:
                self.next_bolt = now + random.uniform(0.3, 0.8)
            # spawn tetes hujan berlapis (0=jauh/halus, 1=sedang, 2=dekat/deras)
            for _ in range(16 * power):
                r = random.random()
                if r < 0.55:
                    layer = 0
                    spd = random.uniform(14, 22) * S
                    ln = random.uniform(12, 22) * S
                elif r < 0.88:
                    layer = 1
                    spd = random.uniform(24, 34) * S
                    ln = random.uniform(24, 40) * S
                else:
                    layer = 2
                    spd = random.uniform(36, 48) * S
                    ln = random.uniform(40, 62) * S
                self.drops.append([random.uniform(-40 * S, w + 80 * S),
                                   random.uniform(-40 * S, -5), spd, ln, layer])

            if now >= self.next_bolt:
                self.bolt = self.make_bolt(w, h)
                self.bolt_time = now
                self.next_bolt = now + random.uniform(0.9, 2.4) / power
        self.was_active = active

        # suasana mendung realistis (sedikit desaturasi + nuansa abu-biru dingin)
        if I > 0.02:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            desat = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cool = cv2.addWeighted(frame, 1 - 0.35 * I, desat, 0.35 * I, 0)
            overcast = np.full_like(frame, (58, 46, 38))
            frame = cv2.addWeighted(cool, 1 - 0.32 * I, overcast, 0.32 * I, 0)

            # kabut tipis hujan di bagian bawah layar
            mist_h = max(1, int(h * 0.35))
            grad = np.linspace(0.0, 0.20 * I, mist_h, dtype=np.float32)[:, None, None]
            roi = frame[h - mist_h:h].astype(np.float32)
            mist_col = np.array([185, 175, 165], dtype=np.float32)
            frame[h - mist_h:h] = np.clip(roi * (1.0 - grad) + mist_col * grad, 0, 255).astype(np.uint8)

        # hitung kilatan petir lebih dulu agar menerangi tetes hujan
        age = now - self.bolt_time
        flash = 0.0
        if self.bolt is not None and age < 0.38:
            flash = (0.48 * max(0.0, 1 - age / 0.35)
                     + 0.25 * max(0.0, 1 - abs(age - 0.12) / 0.055))

        # gambar tetes hujan ke layer transparan (efek air bening + motion blur)
        if self.drops or self.splashes:
            rain_layer = np.zeros_like(frame)
            alive_drops = []
            # warna air tipis agar saat di-add terlihat transparan realistis
            layer_colors = [
                (65, 60, 55),    # jauh: sangat tipis
                (105, 98, 92),   # sedang
                (145, 138, 130), # dekat: lebih jelas
            ]
            for d in self.drops:
                x, y, speed, length, layer = d
                dx = wind * (length / (24.0 * S))
                col = layer_colors[layer]
                thick = max(1, int(2 * S)) if layer == 2 else 1
                cv2.line(rain_layer, (int(x), int(y)),
                         (int(x + dx), int(y + length)),
                         col, thick, cv2.LINE_AA)
                d[0] += wind * (speed / (22.0 * S))
                d[1] += speed

                # cipratan air saat menyentuh area bawah
                if layer >= 1 and y > h * 0.78 and random.random() < 0.14:
                    self.splashes.append([x, min(h - 3, y + length * 0.5), 0, random.randint(4, 7)])
                elif d[1] < h + 50:
                    alive_drops.append(d)
            self.drops = alive_drops

            # gambar cipratan air kecil
            alive_splashes = []
            for sp in self.splashes:
                sx, sy, sp_age, max_age = sp
                prog = sp_age / max_age
                fade = 1.0 - prog
                rx = max(1, int((2 + 9 * prog) * S))
                ry = max(1, int((1 + 3 * prog) * S))
                scol = (int(130 * fade), int(125 * fade), int(120 * fade))
                cv2.ellipse(rain_layer, (int(sx), int(sy)), (rx, ry),
                            0, 0, 360, scol, 1, cv2.LINE_AA)
                sp[2] += 1
                if sp[2] < max_age:
                    alive_splashes.append(sp)
            self.splashes = alive_splashes

            # motion-blur ringan agar garis hujan menyatu natural
            rain_layer = cv2.blur(rain_layer, (2, 2))
            if flash > 0.05:
                rain_layer = cv2.convertScaleAbs(rain_layer, alpha=1.0 + flash * 1.4)
            frame = cv2.add(frame, rain_layer)

        # petir + cahaya awan di atas
        if self.bolt is not None and age < 0.38:
            if age < 0.22 and not (0.08 < age < 0.115):
                layer = np.zeros_like(frame)
                for idx, pts in enumerate(self.bolt):
                    k = 1.0 if idx == 0 else 0.55
                    arr = np.array(pts, np.int32).reshape(-1, 1, 2)
                    cv2.polylines(layer, [arr], False, (210, 140, 70),
                                  max(1, int(9 * S * k)), cv2.LINE_AA)
                    cv2.polylines(layer, [arr], False, (255, 215, 165),
                                  max(1, int(4 * S * k)), cv2.LINE_AA)
                    cv2.polylines(layer, [arr], False, (255, 255, 255),
                                  max(1, int(1.8 * S * k)), cv2.LINE_AA)
                frame = cv2.add(frame, layer)
            if flash > 0.01:
                frame = cv2.addWeighted(frame, 1 - flash,
                                        np.full_like(frame, (245, 240, 235)), flash, 0)
        return frame


# ----------------------------------------- efek: disko aesthetic di belakang ---
# Palet warna neon aesthetic (BGR): Cyan, Magenta, Ungu, Pink Neon, Biru Elektrik
AESTHETIC_PALETTE = [
    (255, 220, 45),   # cyber cyan
    (195, 55, 255),   # electric magenta
    (245, 75, 160),   # royal violet
    (165, 90, 255),   # neon rose
    (255, 130, 60),   # electric blue
]


class Disco:
    def __init__(self):
        self.intensity = 0.0
        # partikel bokeh melayang lembut (x, y, vx, vy, radius_norm, color_idx, phase)
        self.orbs = [
            [random.random(), random.random(),
             random.uniform(-0.0018, 0.0018), random.uniform(-0.0022, -0.0005),
             random.uniform(22, 58), i % len(AESTHETIC_PALETTE), random.uniform(0, 6.28)]
            for i in range(14)
        ]
        # partikel kilau halus yang berkelip lembut (x, y, phase, speed, size)
        self.glitter = [
            [random.random(), random.random(),
             random.uniform(0, 6.28), random.uniform(2.0, 5.0), random.choice([1, 2, 2])]
            for _ in range(28)
        ]

    @staticmethod
    def lerp_color(c1, c2, t):
        return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))

    def smooth_color(self, phase):
        n = len(AESTHETIC_PALETTE)
        p = phase % n
        i = int(p)
        return self.lerp_color(AESTHETIC_PALETTE[i], AESTHETIC_PALETTE[(i + 1) % n], p - i)

    @staticmethod
    def glow(img, sigma):
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)))
        small = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.resize(small, (w, h))

    def draw_lasers(self, img, w, h, t, power, S, beat):
        emitters = [(0.08, 0.0), (0.92, 0.0), (0.5, 0.0)]
        if power >= 2:
            emitters += [(0.28, 0.0), (0.72, 0.0)]  # 2 tangan = laser lebih banyak
        cx, cy = w / 2, h * 0.62
        length = 2 * math.hypot(w, h)
        for ei, (ex, ey) in enumerate(emitters):
            ox, oy = ex * w, ey * h
            color = self.smooth_color(t * 0.45 + ei * 1.1)
            dim = tuple(int(c * (0.28 + 0.14 * beat)) for c in color)
            core = tuple(min(255, int(c * 0.85 + 40)) for c in color)
            base = math.atan2(cy - oy, cx - ox)
            for k in range(4):
                ang = base + math.radians(48) * math.sin(t * 1.25 + k * 0.85 + ei * 1.4)
                p0 = (int(ox), int(oy))
                p1 = (int(ox + math.cos(ang) * length), int(oy + math.sin(ang) * length))
                cv2.line(img, p0, p1, dim, max(1, int(6 * S)), cv2.LINE_AA)
                cv2.line(img, p0, p1, core, max(1, int(1.6 * S)), cv2.LINE_AA)

    def update_draw(self, frame, active, power, mask, now):
        h, w = frame.shape[:2]
        S = w / 640.0
        self.intensity += ((1.0 if active else 0.0) - self.intensity) * 0.12
        I = self.intensity
        if I < 0.02:
            return frame
        t = now
        # denyut ketukan halus (tidak menyilaukan)
        beat = (0.5 + 0.5 * math.sin(t * 5.2)) ** 3

        # latar belakang nuansa malam ungu-biru gelap ala klub aesthetic
        bg = cv2.convertScaleAbs(frame, alpha=0.30)
        ambient = np.full_like(frame, (42, 14, 34))
        bg = cv2.addWeighted(bg, 0.72, ambient, 0.28, 0)

        # sorot lampu volumetrik lembut + bokeh melayang
        spot_layer = np.zeros_like(frame)
        n_beams = 4 + (power - 1) * 2
        for i in range(n_beams):
            color = self.smooth_color(t * 0.35 + i * 0.9)
            soft_col = tuple(int(c * (0.42 + 0.18 * beat)) for c in color)
            x0 = (i + 0.5) * w / n_beams
            angle = math.sin(t * 1.15 + i * 1.35) * 0.58
            x1 = x0 + math.tan(angle) * h
            pts = np.array([[x0 - 6 * S, 0], [x0 + 6 * S, 0],
                            [x1 + 125 * S, h], [x1 - 125 * S, h]], dtype=np.int32)
            cv2.fillPoly(spot_layer, [pts], soft_col)

        for orb in self.orbs:
            orb[0] = (orb[0] + orb[2]) % 1.0
            orb[1] = (orb[1] + orb[3]) % 1.0
            pulse = 0.75 + 0.25 * math.sin(t * 1.8 + orb[6])
            c = self.smooth_color(orb[5] + t * 0.2)
            oc = tuple(int(v * 0.55 * pulse) for v in c)
            cv2.circle(spot_layer, (int(orb[0] * w), int(orb[1] * h)),
                       max(2, int(orb[4] * S * pulse)), oc, -1, cv2.LINE_AA)

        # blur lembut agar sorot & bokeh terlihat seperti cahaya nyata
        glow_bg = self.glow(spot_layer, 8)
        bg = cv2.add(bg, cv2.convertScaleAbs(glow_bg, alpha=0.75))

        # laser aesthetic di belakang badan
        lasers = np.zeros_like(frame)
        self.draw_lasers(lasers, w, h, t, power, S, beat)
        lasers = cv2.add(lasers, self.glow(lasers, 4))
        bg = cv2.add(bg, lasers)

        # kilauan halus berkelip lembut (tidak acak kasar)
        for sp in self.glitter:
            tw = max(0.0, math.sin(t * sp[3] + sp[2])) ** 4
            if tw > 0.15:
                gx, gy = int(sp[0] * w), int(sp[1] * h)
                v = int(235 * tw)
                cv2.circle(bg, (gx, gy), max(1, int(sp[4] * S * 0.8)),
                           (v, int(v * 0.9), 255), -1, cv2.LINE_AA)

        # badan di depan dengan pencahayaan neon aesthetic yang lembut
        wash_col = self.smooth_color(t * 0.5)
        wash = np.full_like(frame, wash_col)
        person = cv2.addWeighted(frame, 0.84, wash, 0.16 + 0.05 * beat, 0)
        if mask is not None:
            m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(m, (0, 0), 3)
            m3 = np.clip(m, 0.0, 1.0)[..., None]
            bg = (person.astype(np.float32) * m3 + bg.astype(np.float32) * (1.0 - m3)).astype(np.uint8)
        return cv2.addWeighted(frame, 1 - I, bg, I, 0)


# ----------------------------------------------------------------- main ----
def main():
    cap, cfg = select_camera()
    if cap is None:
        print("Keluar.")
        return

    rain, hearts, disco = Rain(), Hearts(), Disco()
    last_seen = {"rain": 0.0, "heart": 0.0, "disco": 0.0}
    power = {"rain": 1, "heart": 1, "disco": 1}

    display_width = DISPLAY_WIDTH
    need_resize = True
    fullscreen = False
    spawn_tick = 0
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    with mp_hands.Hands(max_num_hands=2,
                        model_complexity=MODEL_COMPLEXITY,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5) as hands, \
            mp_selfie.SelfieSegmentation(model_selection=1) as selfie:
        while True:
            ok, raw = cap.read()
            if not ok:
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue

            raw = cv2.flip(raw, 1)  # mode cermin
            fh, fw = raw.shape[:2]

            # gambar kecil untuk deteksi (ringan), gambar besar untuk ditampilkan
            if fw > PROCESS_WIDTH:
                small = cv2.resize(raw, (PROCESS_WIDTH, int(fh * PROCESS_WIDTH / fw)))
            else:
                small = raw
            if fw != display_width:
                frame = cv2.resize(raw, (display_width, int(fh * display_width / fw)))
            else:
                frame = raw
            h, w = frame.shape[:2]
            S = w / 640.0
            now = time.time()

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            counts = {"rain": 0, "heart": 0, "disco": 0}
            heart_pts = []  # (x, y, jumlah hati yang muncul)
            big_pts = []    # posisi hati besar

            if res.multi_hand_landmarks:
                hand_list = [hd.landmark for hd in res.multi_hand_landmarks]
                center = two_hand_heart(hand_list)  # cek love 2 tangan lebih dulu

                for i, hand in enumerate(res.multi_hand_landmarks):
                    lm = hand.landmark
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    side = res.multi_handedness[i].classification[0].label
                    side_id = "Kiri" if side == "Left" else "Kanan"
                    up = fingers_up(lm)

                    gesture = ""
                    if center:
                        counts["heart"] += 1
                        gesture = "Love 2 tangan"
                    elif is_finger_heart(lm, up):
                        counts["heart"] += 1
                        px = (lm[4].x + lm[8].x) / 2 * w
                        py = (lm[4].y + lm[8].y) / 2 * h
                        heart_pts.append((px, py, 2))   # sedang (awal 3)
                        big_pts.append((px, py))
                        gesture = "Love"
                    elif is_thumb_down(lm, up):
                        counts["rain"] += 1
                        gesture = "Jempol bawah"
                    elif is_rock(lm, up):
                        counts["disco"] += 1
                        gesture = "Metal"

                    x, y = int(lm[0].x * w), int(lm[0].y * h)
                    text = f"{side_id}: {sum(up)} jari"
                    if gesture:
                        text += f" | {gesture}"
                    cv2.putText(frame, text, (int(x - 60 * S), int(y + 40 * S)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * S, (0, 255, 0),
                                max(1, round(1.5 * S)))
                    names = [FINGER_NAMES[k] for k, v in enumerate(up) if v]
                    cv2.putText(frame, ", ".join(names), (int(x - 60 * S), int(y + 65 * S)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * S, (255, 255, 0), 1)

                if center:
                    cxp, cyp = center[0] * w, center[1] * h
                    heart_pts.append((cxp, cyp, 4))     # sedang (awal 6)
                    big_pts.append((cxp, cyp))

            for k, c in counts.items():
                if c > 0:
                    last_seen[k] = now
                    power[k] = min(2, c)  # 2 tangan = efek lebih heboh

            # segmentasi badan hanya dihitung saat disko aktif (supaya ringan)
            mask = None
            if now - last_seen["disco"] < HOLD_TIME or disco.intensity > 0.05:
                try:
                    mask = selfie.process(rgb).segmentation_mask
                except Exception:
                    mask = None

            # terapkan efek
            frame = rain.update_draw(frame, now - last_seen["rain"] < HOLD_TIME,
                                     power["rain"], now)
            frame = disco.update_draw(frame, now - last_seen["disco"] < HOLD_TIME,
                                      power["disco"], mask, now)

            # hati muncul lebih jarang dan jumlah total dibatasi
            spawn_tick += 1
            if (spawn_tick % HEART_SPAWN_EVERY == 0
                    and len(hearts.particles) < HEART_MAX_PARTICLES):
                for (hx, hy, cnt) in heart_pts:
                    hearts.spawn(hx, hy, cnt, S)
            hearts.update_draw(frame, big_pts, S, now)

            # teks bantuan
            cv2.putText(frame, "Jempol bawah=Hujan+Petir | Love=Spam love | Metal=Disko+Laser",
                        (10, int(h - 16 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * S,
                        (255, 255, 255), max(1, round(1.5 * S)))

            if need_resize:
                cv2.resizeWindow(WIN, w, h)
                need_resize = False
            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("q"):
                break
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WIN, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                if not fullscreen:
                    need_resize = True
            elif key in (ord("+"), ord("=")):
                display_width = min(1600, display_width + 160)
                need_resize = True
            elif key in (ord("-"), ord("_")):
                display_width = max(640, display_width - 160)
                need_resize = True
            elif key == ord("c"):  # buka lagi menu pilih kamera
                cap.release()
                cap, new_cfg = select_camera(cfg)
                if cap is None:
                    return
                cfg = new_cfg

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()