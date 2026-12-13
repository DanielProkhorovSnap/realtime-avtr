"""Framing between the browser's 80 ms microphone ticks, the Realtime voice, and 25 Hz AVTR-1."""

import struct
from fractions import Fraction

import numpy as np

RATE = 24000
BLOCK = RATE // 25  # 40 ms
TICK = BLOCK * 2  # 80 ms microphone tick
HEADER = struct.Struct("<IBH")  # index, video type (0 delta, 1 IDR, 2 JPEG), caption size


def pcm(data: bytes):
    if not isinstance(data, bytes) or len(data) != TICK * 2:
        raise ValueError("Expected 80 ms of mono PCM16")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def packet(index, kind, samples, caption, video):
    if len(samples) != BLOCK or not video:
        raise ValueError("Incomplete media frame")
    text = caption.encode("utf-8")
    sound = np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
    return HEADER.pack(index, kind, len(text)) + text + sound + video


class Tracks:
    """Audio windows for AVTR-1's five-frame chunks.

    The speaking track comes from the queued reply, whose future is already known, so
    the avatar's voice is never held back for look-ahead. The listening track is cut at
    exact chunk boundaries a little behind the live microphone, so consecutive windows
    stay contiguous even though the microphone arrives in 80 ms ticks.
    """

    delay = TICK * 3 // 2  # One tick plus network jitter

    def __init__(self, motion):
        self.frames = motion.chunk_size
        self.step = self.frames * BLOCK
        window = (self.frames + motion.future_size) * motion.frame_len + motion.audio_shift
        self.length = (window * RATE + 15999) // 16000
        if self.length < self.step or motion.frame_len != 640:
            raise ValueError("Expected 25 fps AVTR-1 weights")
        self.mic = np.zeros(0, dtype=np.float32)
        self.heard = 0  # Microphone samples received
        self.end = None  # Microphone sample that ends the last window

    def push(self, mic):
        if mic.shape != (TICK,):
            raise ValueError("Unexpected tick size")
        keep = self.length + self.delay + 2 * self.step
        self.mic = np.concatenate((self.mic, mic))[-keep:]
        self.heard += TICK

    def window(self, voice):
        if voice.shape != (self.length,):
            raise ValueError("Unexpected voice window")
        end = self.heard - self.delay if self.end is None else self.end + self.step
        if self.heard - end > self.delay + self.step:
            end = self.heard - self.delay  # Catch up after a stall instead of lagging
        self.end = end
        listen = np.zeros(self.length, dtype=np.float32)
        first = self.heard - len(self.mic)  # Sample index of self.mic[0]
        lo, hi = max(end - self.length, first), min(end, self.heard)
        if hi > lo:
            listen[lo - end + self.length : hi - end + self.length] = self.mic[
                lo - first : hi - first
            ]
        return np.column_stack((voice, listen))


class Blinker:
    """Eyelid closure per 25 fps frame, about 15 blinks a minute.

    People blink irregularly: gaps of 1 to 10 s, sometimes a quick double blink, and
    blinks that differ in depth and speed. Identical, evenly spaced blinks look robotic.
    """

    shapes = (
        (0.35, 0.8, 1.0, 0.75, 0.4, 0.15),
        (0.5, 1.0, 0.7, 0.3),
        (0.3, 0.7, 1.0, 1.0, 0.7, 0.4, 0.15),
    )

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.wait = self.interval()
        self.blink = []

    def interval(self):
        if self.rng.random() < 0.1:
            return int(self.rng.uniform(0.25, 0.5) * 25)  # Double blink
        return int(np.clip(self.rng.gamma(4.0, 1.0), 1.0, 10.0) * 25)

    def next(self, frames):
        out = np.zeros(frames, dtype=np.float32)
        for i in range(frames):
            if not self.blink:
                self.wait -= 1
                if self.wait > 0:
                    continue
                shape = self.shapes[self.rng.integers(len(self.shapes))]
                self.blink = list(np.array(shape) * self.rng.uniform(0.8, 1.0))
            out[i] = self.blink.pop(0)
            if not self.blink:
                self.wait = self.interval()
        return out


class Sway:
    """Slow head drift per 25 fps frame: (yaw, pitch, roll) in degrees.

    Twice-smoothed noise, so it never snaps; about two degrees of yaw and a bit less
    pitch and roll, drifting over a few seconds, like a person holding still. It runs
    continuously, so speaking and listening blend without jumps.
    """

    spread = np.array([2.0, 1.4, 0.7])  # Typical deviation in degrees
    seconds = 2.5  # How long a drift lasts

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        a = self.a = np.exp(-1 / (self.seconds * 25))
        # A unit-variance AR(1) smoothed by the same pole has variance (1+a^2)/(1+a)^2.
        self.scale = self.spread * (1 + a) / np.sqrt(1 + a * a)
        self.fast = np.zeros(3)
        self.slow = np.zeros(3)

    def next(self, frames):
        out = np.zeros((frames, 3))
        for i in range(frames):
            noise = self.rng.standard_normal(3)
            self.fast = self.a * self.fast + np.sqrt(1 - self.a**2) * noise
            self.slow = self.a * self.slow + (1 - self.a) * self.fast
            out[i] = self.slow * self.scale
        return out


class Encoder:
    """AVC Annex B when the browser supports WebCodecs. JPEG otherwise."""

    def __init__(self, h264):
        self.codec = None
        self.index = 0
        if h264:
            import av

            codec = av.CodecContext.create("libx264", "w")
            codec.width, codec.height = 1280, 720
            codec.pix_fmt = "yuv420p"
            codec.time_base = Fraction(1, 25)
            codec.framerate = Fraction(25)
            # Constrained Baseline: every browser decoder supports it. Main profile at
            # 5 Mbps broke playback in a real browser although headless Chromium coped.
            codec.bit_rate = 2_500_000
            codec.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "profile": "baseline",
                "level": "3.1",
                # The socket is lossless, so keyframes are only for the start. A 2 s
                # interval sent ~400 KiB bursts that stalled slower links; VBV caps them.
                "x264-params": "keyint=250:repeat-headers=1:annexb=1:bframes=0"
                ":vbv-maxrate=2500:vbv-bufsize=500",
            }
            codec.open()
            self.codec = codec

    def encode(self, i420, sound, word):
        if self.codec:
            import av

            frame = av.VideoFrame.from_ndarray(i420, format="yuv420p")
            frame.pts = self.index
            parts = self.codec.encode(frame)
            if len(parts) != 1:
                raise RuntimeError("The encoder buffered a video frame")
            video, kind = bytes(parts[0]), int(parts[0].is_keyframe)
        else:
            video, kind = jpeg(i420, 960), 2
        data = packet(self.index, kind, sound, word, video)
        self.index += 1
        return data


def jpeg(i420, width):
    import cv2

    bgr = cv2.cvtColor(i420, cv2.COLOR_YUV2BGR_I420)
    if bgr.shape[1] != width:
        bgr = cv2.resize(bgr, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90 if width == 1280 else 76])
    if not ok:
        raise RuntimeError("Could not encode frame")
    return encoded.tobytes()
