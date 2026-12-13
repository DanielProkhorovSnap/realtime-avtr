"""A real back-and-forth call with Lena, composed into a LinkedIn video.

    uv run --python 3.12 --with playwright --with websockets --with av --with numpy \
        --with pillow --with opencv-python-headless python tests/e2e/conversation.py "<call link>" NAME
    ... python tests/e2e/conversation.py compose NAME     # re-render the video only

A synthetic caller voice follows the shared SCRIPT (script.py) into a PipeWire virtual
microphone and Lena answers live through the normal app in Chromium, interrupted where the
script says so. The page hands
every media packet it receives to this script together with its scheduled play time, so
the video shows exactly the frames and sound the browser played, at full resolution. The
result is artifacts/e2e/NAME/linkedin.mp4 (1080x1350, H.264 and AAC).
"""

import asyncio
import base64
import json
import re
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from call import MIC, chromium, open_page, pipewire, speak
from script import CALLER, SCRIPT

HEADER = struct.Struct("<IBH")
RATE = 24000
LOUD = 0.02
FPS = 25
CARD = 8.0  # Seconds of the closing card that shows how Lena was built
HOLD = 2.6  # Seconds a caption line stays up: the voice session sends text about every 2.2 s
FONT = "/usr/share/fonts/truetype/noto/NotoSans-{}.ttf"
# The review finding the closing card shows: the take, where to look, and the reviewer's words.
FINDING = (
    "fix8-cold",
    10.95,
    "\u201cCompletely misses the initial \u2018Ah.\u2019 +640 ms to first visible opening.\u201d",
)

# Runs in the page before the call: every packet goes to Python with the time its frame
# will play on the page's audio clock, or -1 when the player skipped it as silence.
HOOK = """(() => {
  const receive = Player.prototype.receive;
  Player.prototype.receive = function (data) {
    const before = this.frames.at(-1);
    receive.call(this, data);
    const f = this.frames.at(-1);
    const bytes = new Uint8Array(data); let text = "";
    for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
    window.__sink(btoa(text), f && f !== before ? f.at : -1, this.context.currentTime);
  };
})()"""


class Call:
    def __init__(self):
        self.packets = []  # (index, play time or -1, packet bytes)
        self.clock = []  # (wall time, page audio time)
        self.loud_until = -1.0  # Page audio time when Lena's latest loud sound ends
        self.words = []  # (page audio time, caption text) Lena has said
        self.now = 0.0
        self.changed = asyncio.Event()

    def sink(self, data, at, now):
        packet = base64.b64decode(data)
        index, _, size = HEADER.unpack_from(packet)
        self.packets.append((index, at, packet))
        self.clock.append((time.monotonic(), now))
        self.now = now
        pcm = np.frombuffer(packet[7 + size : 7 + size + 1920], "<i2") / 32768
        if at >= 0 and size:
            self.words.append((at, packet[7 : 7 + size].decode()))
        if at >= 0 and np.sqrt(np.mean(pcm**2)) > LOUD:
            self.loud_until = max(self.loud_until, at + 0.04)
        self.changed.set()

    def page_time(self, wall):
        offsets = [w - n for w, n in self.clock[-200:]]
        return wall - float(np.median(offsets))

    async def until(self, condition, seconds):
        """Wait for a condition on the received media; False if it did not happen in time."""
        try:
            async with asyncio.timeout(seconds):
                while not condition():
                    self.changed.clear()
                    await self.changed.wait()
        except TimeoutError:
            return False
        return True

    def speaking_since(self, start):
        return self.loud_until >= start

    def heard(self, words, since):
        said = "".join(text for at, text in self.words if since <= at <= self.now).lower()
        return all(word.lower() in said for word in words)

    def quiet(self):
        return self.loud_until > 0 and self.now - self.loud_until > 1.0


async def record(link, out):
    from playwright.async_api import async_playwright

    lines = []
    for i, (text, _) in enumerate(SCRIPT):
        seconds = await speak(text, out / f"caller{i}.wav", CALLER)
        lines.append(seconds)
        print(f"caller line {i + 1}: {seconds:.1f}s", flush=True)
    call, said = Call(), []
    pipewire(True)
    env = dict(__import__("os").environ, PULSE_SINK="avtr_e2e_out", PULSE_SOURCE="avtr_e2e_mic")
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                executable_path=chromium(),
                headless=True,
                env=env,
                ignore_default_args=["--mute-audio"],
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            page = await browser.new_page()
            await page.add_init_script(MIC)
            await page.expose_function("__sink", call.sink)
            await open_page(page, link)
            await page.wait_for_function(
                "document.querySelector('#status')?.textContent.includes('Ready')", timeout=30000
            )
            await page.evaluate(HOOK)
            await page.click("#call")
            await page.wait_for_function(
                "document.querySelector('#status')?.textContent.includes('Live')", timeout=240000
            )
            print("live; waiting for the greeting", flush=True)
            await call.until(lambda: call.speaking_since(0), 15)
            await call.until(call.quiet, 40)
            for i, (text, then) in enumerate(SCRIPT):
                start = call.page_time(time.monotonic())
                await asyncio.to_thread(
                    subprocess.run,
                    ["pw-play", "--target", "avtr_e2e_caller", str(out / f"caller{i}.wav")],
                    check=True,
                )
                said.append(
                    {"text": text, "at": start, "seconds": lines[i], "file": f"caller{i}.wav"}
                )
                spoke = await call.until(
                    lambda after=start + lines[i]: call.speaking_since(after), 20
                )
                print(f"line {i + 1} done; Lena {'answers' if spoke else 'is silent'}", flush=True)
                if isinstance(then, tuple) and spoke:
                    _, seconds, words = then
                    started = call.now
                    await call.until(
                        lambda st=started, sec=seconds, ws=words: (
                            call.quiet() or (call.now - st >= sec and call.heard(ws, st - 1))
                        ),
                        30,
                    )
                    await call.until(lambda: call.now - call.loud_until > 0.25, 3)
                    continue
                await call.until(call.quiet, 40)
            await asyncio.sleep(1.0)
            await page.click("#call")
            await browser.close()
    finally:
        pipewire(False)
    save(out, sorted(call.packets), said)


def save(out, packets, said):
    with open(out / "packets.bin", "wb") as f:
        for index, at, packet in packets:
            f.write(struct.pack("<Idi", index, at, len(packet)) + packet)
    (out / "caller.json").write_text(json.dumps(said, indent=1))
    print(f"recorded {len(packets)} packets", flush=True)


def load(out):
    packets, data = [], (out / "packets.bin").read_bytes()
    pos = 0
    while pos < len(data):
        index, at, size = struct.unpack_from("<Idi", data, pos)
        pos += 16
        packets.append((index, at, data[pos : pos + size]))
        pos += size
    return packets, json.loads((out / "caller.json").read_text())


def spans(track, gap=0.5):
    """Speech spans (start, end) in seconds of a 24 kHz track, merging pauses under gap."""
    hop = RATE // 25
    loud = np.sqrt(np.mean(track[: len(track) // hop * hop].reshape(-1, hop) ** 2, axis=1)) > LOUD
    out = []
    for k in np.flatnonzero(loud):
        t = k / 25
        if out and t - out[-1][1] <= gap:
            out[-1][1] = t + 0.04
        else:
            out.append([t, t + 0.04])
    return [tuple(s) for s in out]


def moments(said, caller_spans, lena_spans, t0):
    """Measured latencies, on the call clock: (time to show, kind, seconds)."""
    found = []
    for line in said:
        start, end = line["at"] - t0, line["at"] - t0 + line["seconds"]
        voiced = [(s, e) for s, e in caller_spans if start - 0.05 <= s < end]
        first, last = voiced[0][0], voiced[-1][1]  # The caller's first and last word
        reply = next((s for s, _ in lena_spans if last < s < last + 6), None)
        if reply is not None:
            found.append((reply, "reply", reply - last))
        cut = next((e for s, e in lena_spans if s < first < e), None)
        if cut is not None:
            found.append((cut, "interrupt", cut - first))
    return sorted(found)


def font(weight, size):
    from PIL import ImageFont

    return ImageFont.truetype(FONT.format(weight), size)


def review(out, frames, lena, t0, said, caller_spans):
    """Write call.mp4 (Lena's video and voice only, as played) and context.md for judge.sh."""
    import av
    import cv2

    duration = len(lena) / RATE
    with av.open(str(out / "call.mp4"), "w") as container:
        vs = container.add_stream("libx264", rate=FPS, options={"crf": "18"})
        vs.width, vs.height, vs.pix_fmt = 1280, 720, "yuv420p"
        aus = container.add_stream("aac", rate=RATE)
        fi, shown = 0, frames[0][1]
        for k in range(int(duration * FPS)):
            while fi < len(frames) and frames[fi][0] <= t0 + k / FPS:
                shown = frames[fi][1]
                fi += 1
            image = cv2.resize(shown, (1280, 720), interpolation=cv2.INTER_AREA)
            for p in vs.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(p)
        for i in range(0, len(lena), 1024):
            chunk = lena[None, i : i + 1024].astype(np.float32)
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
            frame.sample_rate, frame.pts = RATE, i
            for p in aus.encode(frame):
                container.mux(p)
        for stream in (vs, aus):
            for p in stream.encode():
                container.mux(p)

    def clock(t):
        return f"{int(t) // 60:02d}:{t % 60:04.1f}"

    turns = []
    for line in said:
        start, end = line["at"] - t0, line["at"] - t0 + line["seconds"]
        voiced = [(s, e) for s, e in caller_spans if start - 0.05 <= s < end]
        turns.append(f'- {clock(voiced[0][0])}-{clock(voiced[-1][1])}: "{line["text"]}"')
    (out / "context.md").write_text(
        "It is a recording of a live video call with an AI avatar named Lena, rebuilt from the "
        "media packets a real browser received, at the times the browser played them (25 fps). "
        "The audio track is Lena's voice only. The caller is neither visible nor audible.\n\n"
        "Timeline (approximate): Lena greets the caller in the first seconds. The caller then "
        "speaks, in a voice you cannot hear, at these times:\n"
        + "\n".join(turns)
        + "\nLena answers each line. When the caller talks over her she stops mid-sentence; "
        "a mouth that stops together with her voice there is expected.\n\n"
    )


def card(out, portrait, base):
    """The closing card, as a function of time: call, critic, fix, each with real evidence."""
    import av
    from PIL import Image, ImageDraw

    W, H = base.size
    coral, blue, green = (255, 138, 91), (90, 156, 255), (112, 214, 150)
    white, grey, panel = (240, 242, 246), (138, 145, 158), (24, 28, 40)
    heading, body, quote, small = (
        font("Bold", 34),
        font("Regular", 25),
        font("Bold", 26),
        font("Regular", 21),
    )
    take, at, words = FINDING
    crops, want = [], [at + 0.16 * i for i in range(5)]
    with av.open(str(out.parent / take / "call.webm")) as recording:
        for f in recording.decode(video=0):
            if want and f.pts * f.time_base >= want[0]:
                crops.append(f.to_image().crop((230, 40, 410, 260)).resize((170, 208)))
                want.pop(0)
            if not want:
                break
    takes = sorted(
        (p for p in out.parent.glob("*/judge.md") if (p.parent / "report.txt").exists()),
        key=lambda p: p.stat().st_mtime,
    )
    trail = [int(m[1]) for p in takes if (m := re.search(r"lipsync=(\d+)", p.read_text()))]
    mine = re.search(r"lipsync=(\d+) naturalness=(\d+)", (out / "judge.md").read_text())

    def wrap(draw, text, face, width):
        rows, row = [], ""
        for word in text.split():
            if row and draw.textlength(row + " " + word, font=face) > width:
                rows.append(row)
                row = word
            else:
                row = (row + " " + word).strip()
        return rows + [row]

    def step(y, height, number, color, title, text):
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle((40, y, W - 40, y + height), 24, fill=panel + (255,))
        d.rounded_rectangle((64, y + 26, 116, y + 66), 20, fill=color + (255,))
        d.text((90, y + 46), number, font=font("Bold", 22), fill=(14, 14, 18), anchor="mm")
        d.text((136, y + 24), title, font=heading, fill=white)
        rows = wrap(d, text, body, 520 if number == "01" else W - 220)
        for r, row in enumerate(rows):
            d.text((136, y + 80 + r * 34), row, font=body, fill=grey)
        return layer, d, y + 80 + len(rows) * 34

    one, d, _ = step(
        170,
        230,
        "01",
        coral,
        "Call",
        "A script calls Lena in a real browser and records exactly what a caller sees and hears.",
    )
    thumb = Image.fromarray(portrait).resize((300, 169))
    mask = Image.new("L", thumb.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 299, 168), 16, fill=255)
    one.paste(thumb, (W - 360, 200), mask)
    two, d, y = step(
        420,
        540,
        "02",
        blue,
        "Critic: GPT-6.3 Astra",
        "Watches each recording with its sound, frame by frame, and writes a timestamped review.",
    )
    for r, row in enumerate(wrap(d, words, quote, W - 220)):
        d.text((136, y + 14 + r * 36), row, font=quote, fill=white)
    d.text(
        (136, y + 92), f"Review of an earlier take, at 00:{round(at):02d}", font=small, fill=grey
    )
    for i, crop in enumerate(crops):
        two.paste(crop, (136 + i * 178, y + 132))
    d.text(
        (136, y + 350),
        "Her voice says \u201cAh\u201d, her mouth stays shut.",
        font=small,
        fill=grey,
    )
    three, d, y = step(
        980,
        320,
        "03",
        green,
        "Fix, deploy, call again",
        "My coding agent fixes the cause, redeploys to the L40S on Modal and calls again.",
    )
    d.text((136, y + 12), f"Lip sync over {len(trail)} judged takes", font=small, fill=grey)
    for i, score in enumerate(trail):
        x = 136 + i * 46
        d.rounded_rectangle((x, y + 120 - score * 9, x + 30, y + 120), 6, fill=green + (255,))
        d.text((x + 15, y + 124), str(score), font=small, fill=white, anchor="ma")
    d.text((640, y + 12), "THIS CALL, JUDGED BY ASTRA", font=small, fill=grey)
    d.text((640, y + 44), f"Lip sync {mine[1]}/10", font=heading, fill=white)
    d.text((640, y + 90), f"Naturalness {mine[2]}/10", font=heading, fill=white)
    top = base.copy()
    t = ImageDraw.Draw(top)
    t.text((44, 54), "How Lena was built", font=font("Bold", 44), fill=white)
    t.text((44, 114), "An AI critic in the loop", font=font("Regular", 25), fill=grey)

    def render(seconds):
        img = top.copy().convert("RGBA")
        for i, layer in enumerate((one, two, three)):
            alpha = min(1.0, max(0.0, (seconds - 0.3 - i * 0.9) / 0.4))
            if alpha:
                faded = layer.copy()
                faded.putalpha(layer.getchannel("A").point(lambda a, s=alpha: int(a * s)))
                img.alpha_composite(faded)
        return img.convert("RGB")

    return render


def compose(out):
    import av
    import cv2
    from PIL import Image, ImageDraw, ImageFilter

    packets, said = load(out)
    title, lead, caption = font("Bold", 44), font("Regular", 25), font("Bold", 31)
    label, chip, small = font("Bold", 22), font("Bold", 24), font("Regular", 21)

    # Decode every frame (skipped ones too, as the decoder needs them) and keep the played.
    decoder = av.CodecContext.create("h264", "r")
    frames, lena_pcm, words = [], [], []
    for _, at, packet in packets:
        _, kind, size = HEADER.unpack_from(packet)
        text = packet[7 : 7 + size].decode()
        pcm = np.frombuffer(packet[7 + size : 7 + size + 1920], "<i2").astype(np.float32) / 32768
        video = packet[7 + size + 1920 :]
        images = decoder.decode(av.Packet(video)) if kind != 2 else []
        if at < 0:
            continue
        image = (
            images[0].to_ndarray(format="rgb24")
            if images
            else cv2.cvtColor(
                cv2.imdecode(np.frombuffer(video, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
        )
        frames.append((at, image))
        lena_pcm.append((at, pcm))
        if text:
            words.append((at, text))
    t0 = frames[0][0] - 0.3
    t1 = max(frames[-1][0], max(s["at"] + s["seconds"] for s in said)) + 1.0
    n = int((t1 - t0) * RATE)
    lena, caller = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for at, pcm in lena_pcm:
        i = int((at - t0) * RATE)
        lena[i : i + len(pcm)] = pcm[: max(0, n - i)]
    for line in said:
        with wave.open(str(out / line["file"])) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        i = int((line["at"] - t0) * RATE)
        caller[i : i + len(pcm)] += pcm[: max(0, n - i)]

    hop = RATE // 25
    env = {
        name: np.sqrt(np.mean(track[: len(track) // hop * hop].reshape(-1, hop) ** 2, axis=1))
        for name, track in (("caller", caller), ("lena", lena))
    }
    talk = {name: spans(track) for name, track in (("caller", caller), ("lena", lena))}
    events = moments(said, talk["caller"], talk["lena"], t0)
    review(out, frames, lena, t0, said, talk["caller"])
    (out / "latency.json").write_text(
        json.dumps([{"at": t, "kind": k, "seconds": round(s, 3)} for t, k, s in events], indent=1)
    )
    print("measured:", ", ".join(f"{k} {s:.2f}s" for _, k, s in events), flush=True)

    W, H, fps, duration = 1080, 1350, 25, t1 - t0
    coral, blue, white, grey = (255, 138, 91), (90, 156, 255), (240, 242, 246), (138, 145, 158)
    colors = {"caller": blue, "lena": coral}
    base = Image.new("RGB", (W, H))
    top, bottom = np.array([10, 12, 18]), np.array([18, 22, 34])
    ramp = (top + (bottom - top) * np.linspace(0, 1, H)[:, None]).astype(np.uint8)
    base.paste(Image.fromarray(np.repeat(ramp[:, None, :], W, axis=1)))
    backdrop = base.copy()  # The closing card's background, before any call text
    d = ImageDraw.Draw(base)
    d.text((44, 38), "Planning a weekend with Lena", font=title, fill=white)
    d.text((44, 98), "A real, unedited call with a custom AVTR-1 avatar", font=lead, fill=grey)
    vx, vy, vw, vh = 40, 150, 1000, 563
    mask = Image.new("L", (vw, vh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, vw - 1, vh - 1), 28, fill=255)
    glow = Image.new("RGBA", (W, vy + vh + 80), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(
        (vx - 6, vy - 6, vx + vw + 6, vy + vh + 6), 34, fill=coral + (255,)
    )
    glow = glow.filter(ImageFilter.GaussianBlur(22))
    lanes = {"caller": 846, "lena": 976}
    names = {"caller": "CALLER", "lena": "LENA"}
    tl_y = 1128
    d.text(
        (44, 1214),
        "Custom AVTR-1 avatar  \u00b7  1\u00d7 NVIDIA L40S on Modal  \u00b7  25 fps, rendered live",
        font=small,
        fill=grey,
    )
    d.text(
        (44, 1246),
        "Voice: gpt-realtime-2.1 on Azure OpenAI  \u00b7  caller voice is synthetic",
        font=small,
        fill=grey,
    )
    d.text(
        (44, 1290),
        "Delays from the caller's last word, measured in the browser: voice AI, GPU and network",
        font=small,
        fill=(98, 104, 116),
    )

    container = av.open(str(out / "linkedin.mp4"), "w")
    vs = container.add_stream(
        "libx264", rate=fps, options={"crf": "18", "preset": "medium", "movflags": "+faststart"}
    )
    vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
    aus = container.add_stream("aac", rate=48000)
    aus.layout, aus.bit_rate = "stereo", 192000

    def pill(draw, xy, text, fill, ink, f=label, pad=14):
        x, y = xy
        w = draw.textlength(text, font=f) + 2 * pad
        draw.rounded_rectangle((x, y, x + w, y + 38), 19, fill=fill)
        draw.text((x + pad, y + 19), text, font=f, fill=ink, anchor="lm")
        return x + w

    fi, shown, wi = 0, frames[0][1], 0
    lena_line, lena_end, level = "", -1.0, 0.0
    for k in range(int(duration * fps)):
        t = t0 + k / fps
        rel = k / fps
        while fi < len(frames) and frames[fi][0] <= t:
            shown = frames[fi][1]
            fi += 1
        while wi < len(words) and words[wi][0] <= t:
            lena_line = (lena_line if t - lena_end < HOLD else "") + words[wi][1]
            lena_end = words[wi][0]
            wi += 1
        speaking = {
            name: rel * fps < len(e) and e[max(0, k - 5) : k + 1].max() > LOUD
            for name, e in env.items()
        }
        level += ((1.0 if speaking["lena"] else 0.0) - level) * 0.15
        img = base.copy()
        if level > 0.02:
            alpha = glow.getchannel("A").point(lambda a, s=level: int(a * 0.55 * s))
            img.paste(Image.new("RGB", glow.size, coral), (0, 0), alpha)
        img.paste(
            Image.fromarray(cv2.resize(shown, (vw, vh), interpolation=cv2.INTER_AREA)),
            (vx, vy),
            mask,
        )
        draw = ImageDraw.Draw(img)
        pill(
            draw,
            (vx + 20, vy + 20),
            f"     LIVE {int(rel) // 60}:{int(rel) % 60:02d}",
            (0, 0, 0),
            white,
        )
        dot = (255, 72, 72) if k % 25 < 18 else (110, 30, 30)
        draw.ellipse((vx + 36, vy + 32, vx + 50, vy + 46), fill=dot)
        badge = "CUSTOM AVTR-1 AVATAR"
        bw = draw.textlength(badge, font=label) + 28
        pill(draw, (vx + vw - 20 - bw, vy + 20), badge, coral, (16, 16, 20))
        pill(draw, (vx + 20, vy + vh - 58), "Lena", (0, 0, 0), white, f=chip)
        for at, kind, seconds in events:
            if at <= rel < at + 2.6:
                text = (
                    f"Replied in {seconds:.1f} s"
                    if kind == "reply"
                    else f"Interrupted \u00b7 stopped in {seconds:.1f} s"
                )
                fill = coral if kind == "reply" else blue
                cw = draw.textlength(text, font=chip) + 40
                pill(
                    draw,
                    (vx + vw - 20 - cw, vy + vh - 60),
                    text,
                    fill,
                    (12, 12, 16),
                    f=chip,
                    pad=20,
                )
        line = next((s["text"] for s in said if s["at"] <= t <= s["at"] + s["seconds"] + 0.3), None)
        who = "caller" if line else "lena"
        if line is None and t - lena_end < HOLD:
            line = lena_line.strip()
        if line:
            text = line if len(line) <= 110 else "\u2026" + line[-108:]
            rows, row = [], ""
            for word in text.split():
                if draw.textlength(row + " " + word, font=caption) > W - 110:
                    rows.append(row)
                    row = word
                else:
                    row = (row + " " + word).strip()
            rows.append(row)
            for r, row in enumerate(rows[-2:]):
                draw.text((W // 2, 742 + r * 42), row, font=caption, fill=colors[who], anchor="ma")
        for name, y in lanes.items():
            e, active = env[name], speaking[name]
            col = colors[name] if active else tuple(c // 3 for c in colors[name])
            draw.ellipse((46, y + 6, 60, y + 20), fill=col)
            draw.text((70, y), names[name], font=label, fill=white if active else grey)
            if name == "caller" and all(speaking.values()):
                pill(
                    draw,
                    (70 + draw.textlength(names[name], font=label) + 14, y - 8),
                    "INTERRUPTING",
                    blue,
                    (12, 12, 16),
                )
            for b in range(150):
                j = k - 149 + b
                a = e[j] if 0 <= j < len(e) else 0.0
                h = 2 + min(42.0, np.sqrt(a) * 170)
                x = 46 + b * 6.6
                draw.rounded_rectangle((x, y + 78 - h, x + 4, y + 78 + h), 2, fill=col)
        # Turn timeline: the whole call, speaker segments, interruptions and a playhead.
        x0, x1 = 46, W - 46
        scale = (x1 - x0) / duration
        draw.rounded_rectangle((x0, tl_y, x1, tl_y + 26), 13, fill=(28, 32, 44))
        for name, row in (("caller", 0), ("lena", 1)):
            for s, e in talk[name]:
                draw.rounded_rectangle(
                    (
                        x0 + s * scale,
                        tl_y + 4 + row * 10,
                        x0 + max(e * scale, s * scale + 3),
                        tl_y + 12 + row * 10,
                    ),
                    4,
                    fill=colors[name],
                )
        for at, kind, _ in events:
            if kind == "interrupt":
                x = x0 + at * scale
                draw.polygon([(x - 6, tl_y - 10), (x + 6, tl_y - 10), (x, tl_y - 1)], fill=white)
        px = x0 + rel * scale
        draw.rounded_rectangle((px - 2, tl_y - 6, px + 2, tl_y + 32), 2, fill=white)
        draw.text((x0, tl_y + 36), f"{int(rel) // 60}:{int(rel) % 60:02d}", font=small, fill=grey)
        draw.text(
            (x1, tl_y + 36),
            f"{int(duration) // 60}:{int(duration) % 60:02d}",
            font=small,
            fill=grey,
            anchor="ra",
        )
        for p in vs.encode(av.VideoFrame.from_image(img)):
            container.mux(p)
    closing = (out / "judge.md").exists()  # The card shows Astra's verdict on this call
    if closing:
        render = card(out, frames[len(frames) // 2][1], backdrop)
        for k in range(int(CARD * fps)):
            for p in vs.encode(av.VideoFrame.from_image(render(k / fps))):
                container.mux(p)
    else:
        print("no closing card yet: judge this call with tests/e2e/judge.sh, then compose again")
    for p in vs.encode():
        container.mux(p)

    mix = np.pad(np.clip(lena + caller, -1, 1), (0, int(CARD * RATE) if closing else 0))
    up = np.repeat(mix, 2)  # 24 kHz to 48 kHz
    stereo = np.ascontiguousarray(np.stack([up, up]).astype(np.float32))
    for i in range(0, stereo.shape[1], 1024):
        frame = av.AudioFrame.from_ndarray(stereo[:, i : i + 1024], format="fltp", layout="stereo")
        frame.sample_rate, frame.pts = 48000, i
        for p in aus.encode(frame):
            container.mux(p)
    for p in aus.encode():
        container.mux(p)
    container.close()
    print(f"wrote {out / 'linkedin.mp4'} ({duration:.0f}s)", flush=True)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "artifacts" / "e2e" / sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] != "compose":
        asyncio.run(record(sys.argv[1], out))
    compose(out)
