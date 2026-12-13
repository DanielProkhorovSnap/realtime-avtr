"""Rehearse a scripted call against Lena's real voice session, without the avatar.

    uv run --python 3.12 --with websockets --with numpy --with av python tests/e2e/dialogue.py NAME

Uses the app's own Voice client (Azure OpenAI Realtime, same prompt, voice and turn
detection) on the app's clocks: the caller's microphone in 80 ms ticks and Lena's speech
in 200 ms render chunks, in real time. A synthetic caller follows SCRIPT and interrupts
where the script says so. Writes to artifacts/dialogue/NAME: mix.wav and
lena-rehearsal.m4a (what a caller hears), stereo.wav (caller left, Lena right), and timeline.txt with every turn, what was
said, and the measured delays.
"""

import asyncio
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

from call import speak  # noqa: E402
from script import CALLER, SCRIPT  # noqa: E402

import launch  # noqa: E402
from realtime.media import BLOCK, RATE, TICK, Tracks  # noqa: E402
from realtime.voice import Voice  # noqa: E402

LOUD = 0.02
MOTION = type(
    "Motion", (), {"frame_len": 640, "chunk_size": 5, "future_size": 5, "audio_shift": 80}
)


class Rehearsal:
    def __init__(self):
        self.t0 = time.monotonic()
        self.caller = np.zeros(0, np.float32)  # What the caller said, on the call clock
        self.lena = np.zeros(0, np.float32)  # What a caller would hear from Lena
        self.pending = bytearray()  # Caller speech not yet sent
        self.words = []  # (call time, caption text)
        self.loud_until = -1.0
        self.changed = asyncio.Event()

    def now(self):
        return time.monotonic() - self.t0

    async def microphone(self, voice):
        tick = 0
        while True:
            raw = bytes(self.pending[: TICK * 2]).ljust(TICK * 2, b"\0")
            del self.pending[: TICK * 2]
            await voice.hear(raw)
            self.caller = np.concatenate([self.caller, np.frombuffer(raw, "<i2") / 32768])
            tick += 1
            self.changed.set()
            await asyncio.sleep(max(0.0, tick * TICK / RATE - self.now()))

    async def avatar(self, voice):
        tracks, chunk = Tracks(MOTION), 0
        while True:
            window, words = voice.speak(tracks.frames, tracks.length)
            played = window[: tracks.step]
            at = chunk * tracks.step / RATE
            self.lena = np.concatenate([self.lena, played])
            for i, word in enumerate(words):
                if word:
                    self.words.append((at + i * BLOCK / RATE, word))
            for i in range(tracks.frames):
                if np.sqrt(np.mean(played[i * BLOCK : (i + 1) * BLOCK] ** 2)) > LOUD:
                    self.loud_until = at + (i + 1) * BLOCK / RATE
            chunk += 1
            self.changed.set()
            await asyncio.sleep(max(0.0, chunk * tracks.step / RATE - self.now()))

    async def until(self, condition, seconds):
        try:
            async with asyncio.timeout(seconds):
                while not condition():
                    self.changed.clear()
                    await self.changed.wait()
        except TimeoutError:
            pass
        return condition()

    def heard(self, words, since):
        said = "".join(text for at, text in self.words if since <= at <= self.now()).lower()
        return all(word.lower() in said for word in words)

    def say(self, pcm):
        self.pending += pcm


async def rehearse(out):
    launch.azure()
    lines = []
    for i, (text, _) in enumerate(SCRIPT):
        seconds = await speak(text, out / f"caller{i}.wav", CALLER)
        with wave.open(str(out / f"caller{i}.wav")) as w:
            lines.append(w.readframes(w.getnframes()))
        print(f"caller line {i + 1}: {seconds:.1f}s  {text}", flush=True)
    voice, run = Voice(), Rehearsal()
    events = []
    await voice.start("lena", "marin")
    tasks = [asyncio.create_task(run.microphone(voice)), asyncio.create_task(run.avatar(voice))]
    try:
        await run.until(lambda: run.loud_until > 0, 10)
        await run.until(lambda: run.now() - run.loud_until > 0.6, 15)
        for i, (text, then) in enumerate(SCRIPT):
            start = run.now()
            run.say(lines[i])
            end = start + len(lines[i]) / 2 / RATE
            events.append(("caller", start, end, text))
            await run.until(lambda end=end: run.now() >= end, 15)
            answered = await run.until(lambda end=end: run.loud_until > end, 8)
            if not answered:
                print(f"line {i + 1}: Lena did not answer", flush=True)
                continue
            if isinstance(then, tuple):
                _, seconds, words = then
                started = run.now()
                await run.until(
                    lambda st=started, sec=seconds, ws=words: (
                        run.now() - run.loud_until > 1.0
                        or (run.now() - st >= sec and run.heard(ws, st - 1))
                    ),
                    30,
                )
                await run.until(lambda: run.now() - run.loud_until > 0.25, 3.0)
            else:
                await run.until(lambda: run.now() - run.loud_until > 1.0, 20)
        await run.until(lambda: run.now() - run.loud_until > 0.8, 15)
        await asyncio.sleep(0.5)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await voice.close()
    report(out, run, events)


def segments(track, threshold=LOUD, gap=0.5):
    hop = BLOCK
    loud = [
        np.sqrt(np.mean(track[i : i + hop] ** 2)) > threshold
        for i in range(0, len(track) - hop, hop)
    ]
    spans, start, last = [], None, None
    for k, on in enumerate(loud):
        t = k * hop / RATE
        if on:
            if start is None or t - last > gap:
                if start is not None:
                    spans.append((start, last))
                start = t
            last = t + hop / RATE
    if start is not None:
        spans.append((start, last))
    return spans


def listen(path, mix):
    """AAC copy of the mix for players and phones without WAV support."""
    import av

    up = np.repeat(mix, 2).astype(np.float32)  # 24 kHz to 48 kHz
    stereo = np.ascontiguousarray(np.stack([up, up]))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=48000)
        stream.layout, stream.bit_rate = "stereo", 160000
        for i in range(0, stereo.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                stereo[:, i : i + 1024], format="fltp", layout="stereo"
            )
            frame.sample_rate, frame.pts = 48000, i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def report(out, run, events):
    n = max(len(run.caller), len(run.lena))
    caller = np.pad(run.caller, (0, n - len(run.caller)))
    lena = np.pad(run.lena, (0, n - len(run.lena)))
    for name, channels in (("mix", [np.clip(caller + lena, -1, 1)]), ("stereo", [caller, lena])):
        data = np.stack(channels, axis=1)
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(len(channels)), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
    listen(out / "lena-rehearsal.m4a", np.clip(caller + lena, -1, 1))
    spoken = segments(lena)
    rows = [(s, e, "caller", text) for _, s, e, text in events]
    texts = [[] for _ in spoken]
    for t, word in run.words:
        if spoken:
            nearest = min(
                range(len(spoken)), key=lambda k: max(spoken[k][0] - t, t - spoken[k][1], 0)
            )
            texts[nearest].append(word)
    for (s, e), words in zip(spoken, texts, strict=True):
        rows.append((s, e, "lena", "".join(words).strip()))
    said = " ".join(text for s, e, who, text in rows if who == "lena")
    words = len(said.split())
    fillers = re.findall(
        r"\b(?:oh|ooh|hmm+|mm+|uh|um)\b|(?:^|[.!?—]\s*)well\b", said, re.IGNORECASE
    )
    lines = [
        f"Call length {n / RATE:.1f}s, Lena speaking {sum(e - s for s, e in spoken):.1f}s",
        f"Lena's fillers: {len(fillers)} in {words} words ({100 * len(fillers) / max(words, 1):.1f} per 100): "
        + ", ".join(f.strip(" .!?—").lower() for f in fillers)
        + "\n",
    ]
    for s, e, who, text in sorted(rows):
        lines.append(f"{s:6.2f}-{e:6.2f}s  {'CALLER' if who == 'caller' else 'LENA  '}  {text}")
    lines.append("\nDelays")
    for _, s, e, text in events:
        reply = next((a for a, _ in spoken if a > e), None)
        cut = next(((a, b) for a, b in spoken if a < s < b), None)
        note = f"  '{text[:40]}'"
        if cut:
            lines.append(
                f"  interruption at {s:.2f}s: Lena stopped {cut[1] - s:+.2f}s after the caller cut in{note}"
            )
        if reply is not None:
            lines.append(f"  reply after the caller stopped: {reply - e:.2f}s{note}")
    text = "\n".join(lines)
    (out / "timeline.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    out = ROOT / "artifacts" / "dialogue" / sys.argv[1]
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(rehearse(out))
