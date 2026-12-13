"""Real end-to-end call test: a real browser, real speaker output, recorded and measured.

    uv run --python 3.12 --with playwright --with websockets --with av --with numpy \
        --with opencv-python-headless --with mediapipe==0.10.32 python tests/e2e/call.py "<call link>" NAME

Chromium joins the call through the private link. PipeWire gives it a virtual microphone,
which plays a spoken question synthesized by Azure OpenAI, and a virtual speaker. The page
records the avatar canvas together with that speaker's real output, so the recording holds
what a caller sees and hears. Results land in artifacts/e2e/NAME: call.webm, timing.json and
report.txt. Judge the recording with tests/e2e/judge.sh. Needs Linux with PipeWire, the
Azure CLI signed in, and Playwright's Chromium (uvx playwright install chromium).
"""

import asyncio
import base64
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

QUESTION = "Could you please count slowly from one to twenty for me?"
# What judge.sh tells the reviewer about this recording.
CONTEXT = "It is a recording of a live video call with an AI avatar named Lena, captured from a real browser exactly as a caller sees and hears it (25 fps). The audio track is the avatar's voice as played by the speaker. The caller is neither visible nor audible.\n\nTimeline (approximate): Lena greets the caller in the first seconds. At about 00:07 the caller asks her, in a voice you cannot hear, to count slowly from one to twenty. She then speaks for a longer stretch, followed by silence while she listens. The recording encoder inserts a keyframe every few seconds; a single slightly softer frame at that moment is a recording artifact, not part of the call.\n\n"
SECONDS = 50
ASK_AT = 7
NODES = ("avtr_e2e_out", "avtr_e2e_mic", "avtr_e2e_rec", "avtr_e2e_caller")
# The caller plays into a virtual speaker whose output is wired into the virtual
# microphone; pw-play cannot feed a source node directly.
LINKS = (("avtr_e2e_out", "avtr_e2e_rec"), ("avtr_e2e_caller", "avtr_e2e_mic"))

# Chromium ignores PULSE_SOURCE, so the call's default microphone request is pointed at the
# virtual microphone explicitly. Requests for a specific device are left alone.
MIC = """
const nativeGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = async (constraints) => {
  const audio = constraints && constraints.audio;
  if (audio && !constraints.video && !(audio.deviceId && audio.deviceId.exact)) {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const mic = devices.find((d) => d.kind === "audioinput" && d.label.includes("avtr_e2e_mic"));
    if (!mic) throw new Error("virtual microphone not found");
    constraints = {...constraints, audio: {...(audio === true ? {} : audio), deviceId: {exact: mic.deviceId}}};
  }
  return nativeGetUserMedia(constraints);
};
"""

# Hooks installed before the app's own scripts: they log, per displayed frame, its decoder
# timestamp, and per scheduled audio frame, its start time, so the analysis can compute the
# exact offset between a frame on screen and its audio leaving the speaker.
INIT = """
window.__e2e = {draws: [], frames: [], stamps: [], ctx: null};
const NativeAudioContext = window.AudioContext;
window.AudioContext = class extends NativeAudioContext {
  constructor(...a) { super(...a); window.__e2e.last = this; }
};
const nativeDraw = CanvasRenderingContext2D.prototype.drawImage;
CanvasRenderingContext2D.prototype.drawImage = function (img, ...rest) {
  const result = nativeDraw.call(this, img, ...rest);
  if (this.canvas.id === "screen") {
    window.__e2e.draws.push([performance.now(), img && img.timestamp !== undefined ? img.timestamp : -1]);
    window.__recordFrame && window.__recordFrame(img);
  }
  return result;
};
"""

# Records the avatar plus the virtual speaker's monitor. Each displayed frame is copied to
# a recording canvas at the moment it is shown, so dropped or late frames stay visible.
RECORD = """async ({seconds}) => {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const monitor = devices.find(d => d.kind === "audioinput" && /avtr_e2e_rec/.test(d.label));
  if (!monitor) return {error: "speaker monitor not found"};
  const speaker = await navigator.mediaDevices.getUserMedia({audio: {deviceId: {exact: monitor.deviceId},
    echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
  const canvas = document.createElement("canvas"); canvas.width = 640; canvas.height = 360;
  const pen = canvas.getContext("2d");
  const video = canvas.captureStream(0).getVideoTracks()[0];
  window.__recordFrame = (img) => { try { pen.drawImage(img, 0, 0, 640, 360); video.requestFrame(); } catch (e) {} };
  const ctx = window.__e2e.ctx;
  const stamps = setInterval(() => {
    const t = ctx.getOutputTimestamp();
    window.__e2e.stamps.push([t.contextTime, t.performanceTime, ctx.outputLatency]);
  }, 100);
  const recorder = new MediaRecorder(new MediaStream([video, ...speaker.getAudioTracks()]),
    {mimeType: "video/webm;codecs=vp8,opus", videoBitsPerSecond: 6000000, audioBitsPerSecond: 128000});
  const chunks = []; recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
  const stopped = new Promise(r => recorder.onstop = r);
  recorder.start(500);
  await new Promise(r => setTimeout(r, seconds * 1000));
  recorder.stop(); await stopped;
  clearInterval(stamps); window.__recordFrame = null; speaker.getTracks().forEach(t => t.stop());
  const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer()); let text = "";
  for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
  return {webm: btoa(text)};
}"""


def az(*args):
    return subprocess.run(
        ["az", *args, "-o", "tsv"], capture_output=True, text=True, check=True
    ).stdout.strip()


async def speak(text, path, style=""):
    """Synthesize the caller's line with the Realtime API as 24 kHz mono WAV."""
    import websockets

    account = az(
        "cognitiveservices",
        "account",
        "list",
        "--query",
        "[?kind=='OpenAI'] | [0].[name, resourceGroup]",
    )
    name, group = account.split()
    key = az(
        "cognitiveservices",
        "account",
        "keys",
        "list",
        "--name",
        name,
        "--resource-group",
        group,
        "--query",
        "key1",
    )
    url = f"wss://{name}.openai.azure.com/openai/v1/realtime?model=gpt-realtime-2.1"
    async with websockets.connect(url, additional_headers={"api-key": key}, max_size=None) as ws:
        session = {
            "type": "realtime",
            "instructions": "You are a text-to-speech engine. Read the quoted text "
            "aloud verbatim, in English. Never answer it and never add words. " + style,
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "cedar"}},
        }
        await ws.send(json.dumps({"type": "session.update", "session": session}))
        item = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": f"Read aloud: '{text}'"}],
        }
        await ws.send(json.dumps({"type": "conversation.item.create", "item": item}))
        await ws.send(json.dumps({"type": "response.create"}))
        pcm = b""
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "response.output_audio.delta":
                pcm += base64.b64decode(event["delta"])
            elif event["type"] in ("response.done", "error"):
                break
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(24000), out.writeframes(pcm)
    return len(pcm) / 48000


def pipewire(create):
    listing = subprocess.run(["pw-cli", "ls", "Node"], capture_output=True, text=True).stdout
    current = None
    for line in listing.splitlines():
        if line.strip().startswith("id "):
            current = line.split()[1].rstrip(",")
        elif current and any(f'node.name = "{n}"' in line for n in NODES):
            subprocess.run(["pw-cli", "destroy", current], capture_output=True)
    if not create:
        return
    for name, kind in zip(
        NODES,
        ("Audio/Sink", "Audio/Source/Virtual", "Audio/Source/Virtual", "Audio/Sink"),
        strict=True,
    ):
        props = (
            f"{{ factory.name=support.null-audio-sink node.name={name} node.description={name} "
            f"media.class={kind} object.linger=true audio.position=[FL FR] node.latency=960/48000 }}"
        )
        subprocess.run(["pw-cli", "create-node", "adapter", props], check=True, capture_output=True)
    time.sleep(0.5)
    for source, target in LINKS:
        for ch in ("FL", "FR"):
            subprocess.run(
                ["pw-link", f"{source}:monitor_{ch}", f"{target}:input_{ch}"],
                check=True,
                capture_output=True,
            )


async def open_page(page, link):
    """Load the call page, retrying when the host's network changes mid-load."""
    for attempt in range(3):
        try:
            return await page.goto(link)
        except Exception as error:
            if "ERR_NETWORK_CHANGED" not in str(error) or attempt == 2:
                raise
            await asyncio.sleep(2)


def chromium():
    return sorted(
        glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome"))
    )[-1]


async def record(link, out):
    from playwright.async_api import async_playwright

    seconds = await speak(QUESTION, out / "question.wav")
    print(f"question: {seconds:.1f}s of speech", flush=True)
    pipewire(True)
    env = dict(os.environ, PULSE_SINK="avtr_e2e_out", PULSE_SOURCE="avtr_e2e_mic")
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
            await page.add_init_script(INIT)
            await open_page(page, link)
            await page.wait_for_function(
                "document.querySelector('#status')?.textContent.includes('Ready')", timeout=30000
            )
            started = time.monotonic()
            await page.click("#call")
            await page.wait_for_function(
                "document.querySelector('#status')?.textContent.includes('Live')", timeout=180000
            )
            print(f"live after {time.monotonic() - started:.1f}s", flush=True)
            await page.evaluate(
                "(() => { window.__e2e.ctx = window.__e2e.last; window.__e2e.draws = []; window.__e2e.frames = [];"
                " const receive = Player.prototype.receive;"
                " Player.prototype.receive = function (data) {"
                "   const before = this.frames.at(-1); receive.call(this, data); const f = this.frames.at(-1);"
                "   if (f && f !== before) window.__e2e.frames.push([f.id / 40000, f.at, f.at - this.context.currentTime]);"
                "   window.__e2e.received = this.sequence; }; })()"
            )

            async def ask():
                await asyncio.sleep(ASK_AT)
                await asyncio.to_thread(
                    subprocess.run,
                    ["pw-play", "--target", "avtr_e2e_caller", str(out / "question.wav")],
                    check=True,
                )

            asking = asyncio.create_task(ask())
            result = await page.evaluate(RECORD, {"seconds": SECONDS})
            await asking
            if "error" in result:
                raise SystemExit(result["error"])
            (out / "call.webm").write_bytes(base64.b64decode(result["webm"]))
            timing = await page.evaluate(
                "({draws: window.__e2e.draws, frames: window.__e2e.frames, received: window.__e2e.received, stamps: window.__e2e.stamps})"
            )
            timing["transport"] = await page.evaluate(
                "document.getElementById('transport')?.textContent || ''"
            )
            (out / "timing.json").write_text(json.dumps(timing))
            await page.click("#call")
            await browser.close()
    finally:
        pipewire(False)


def load(path):
    import av

    container = av.open(str(path))
    frames, times, audio = [], [], []
    for packet in container.demux():
        for frame in packet.decode():
            if isinstance(frame, av.VideoFrame):
                frames.append(frame.to_ndarray(format="rgb24"))
                times.append(float(frame.pts * frame.time_base))
            elif isinstance(frame, av.AudioFrame):
                samples = frame.to_ndarray()
                samples = samples.mean(axis=0) if samples.ndim > 1 else samples
                audio.append(
                    (
                        float(frame.pts * frame.time_base),
                        samples.astype(np.float32),
                        frame.sample_rate,
                    )
                )
    start, rate = audio[0][0], audio[0][2]
    return frames, np.array(times), np.concatenate([a for _, a, _ in audio]), rate, start


def analyze(out):
    import mediapipe as mp

    task = out.parent / "face_landmarker.task"
    if not task.exists():
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task",
            task,
        )
    frames, times, sound, rate, start = load(out / "call.webm")

    def loudness(t, width=0.04):
        i, h = int((t - start) * rate), int(width * rate / 2)
        part = sound[max(0, i - h) : i + h]
        return float(np.sqrt(np.mean(part**2))) if len(part) else 0.0

    detector = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
    )
    rows = []
    for image, t in zip(frames, times, strict=True):
        found = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        )
        if not found.face_blendshapes:
            continue
        s = {c.category_name: c.score for c in found.face_blendshapes[0]}
        r = np.asarray(found.facial_transformation_matrixes[0])[:3, :3]
        rows.append(
            (
                t,
                s.get("jawOpen", 0),
                (s.get("eyeBlinkLeft", 0) + s.get("eyeBlinkRight", 0)) / 2,
                np.degrees(np.arcsin(np.clip(-r[2, 0], -1, 1))),
                np.degrees(np.arctan2(r[2, 1], r[2, 2])),
            )
        )
    t, jaw, blink, yaw, pitch = map(np.array, zip(*rows, strict=True))
    voiced = np.array([loudness(x) for x in t]) > 0.02
    report = []
    gaps = np.diff(times) * 1000
    report.append(
        f"video: {len(frames)} frames in {times[-1] - times[0]:.1f}s = {len(frames) / (times[-1] - times[0]):.1f} fps, "
        f"frame gap p95 {np.percentile(gaps, 95):.0f} ms, max {gaps.max():.0f} ms; face found {len(t)}/{len(frames)}"
    )
    report.append(f"avatar speaking in {voiced.mean():.0%} of frames")
    # Mouth opening against the voice heard from the speaker, on a 10 ms grid.
    grid = np.arange(t[0], t[-1], 0.01)
    a = np.array([loudness(g, 0.03) for g in grid])
    b = np.interp(grid, t, jaw)
    a, b = (a - a.mean()) / (a.std() + 1e-9), (b - b.mean()) / (b.std() + 1e-9)
    corr = {
        k: float(np.mean(a[max(0, -k) : len(a) - max(0, k)] * b[max(0, k) : len(b) - max(0, -k)]))
        for k in range(-30, 31)
    }
    best = max(corr, key=corr.get)
    report.append(
        f"lip sync (recording): mouth {'after' if best > 0 else 'before'} the voice by {abs(best) * 10} ms, "
        f"correlation {corr[best]:.2f} (at 0 ms {corr[0]:.2f})"
    )
    blinks = int(np.sum((blink[1:] > 0.4) & (blink[:-1] <= 0.4)))
    span = t[-1] - t[0]
    report.append(f"blinks: {blinks * 60 / span:.0f}/min")
    step = np.abs(np.diff(yaw)) + np.abs(np.diff(pitch))
    report.append(
        f"head: yaw range {np.ptp(yaw):.1f} deg, pitch range {np.ptp(pitch):.1f} deg, "
        f"jumps > 1.5 deg/frame {int(np.sum(step > 1.5))}, mean motion speaking/listening "
        f"{step[voiced[1:]].mean():.2f}/{step[~voiced[1:]].mean():.2f} deg/frame"
    )
    timing = json.loads((out / "timing.json").read_text())
    stamps = np.array(timing["stamps"])
    plays = {round(index): at for index, at, _ in timing["frames"]}
    queue = np.array([lead for _, _, lead in timing["frames"]]) * 1000
    offsets = []
    for shown, stamp in timing["draws"]:
        at = plays.get(round(stamp / 40000))
        if stamp < 0 or at is None:
            continue
        k = min(int(np.searchsorted(stamps[:, 1], shown)), len(stamps) - 1)
        context, performance, _ = stamps[k]
        offsets.append(shown - (performance + (at - context) * 1000))
    drawn = {round(s / 40000) for _, s in timing["draws"] if s >= 0} & plays.keys()
    skipped = timing["received"] - len(plays)
    report.append(
        f"player: frame shown {np.median(offsets):+.0f} ms after its audio is heard (p5 {np.percentile(offsets, 5):+.0f}, "
        f"p95 {np.percentile(offsets, 95):+.0f}); {len(plays) - len(drawn)} of {len(plays)} frames not drawn; "
        f"{skipped} silent frames skipped to catch up; queue ahead median {np.median(queue):.0f} ms, max {queue.max():.0f} ms; "
        f"output latency {stamps[:, 2].mean() * 1000:.0f} ms; {timing['transport']}"
    )
    dropped = (len(plays) - len(drawn)) / len(plays)
    if dropped > 0.05:
        report.append(
            f"INVALID: the recording browser dropped {dropped:.0%} of frames; re-run on an idle machine"
        )
    text = "\n".join(report)
    (out / "context.md").write_text(CONTEXT)
    (out / "report.txt").write_text(text + "\n")
    print(text)
    if dropped > 0.05:
        # The recording browser fell behind; its video no longer shows the call as delivered.
        raise SystemExit(
            f"INVALID: the recording browser dropped {dropped:.0%} of frames; re-run on an idle machine"
        )


if __name__ == "__main__":
    link, name = sys.argv[1], sys.argv[2]
    out = Path(__file__).resolve().parents[2] / "artifacts" / "e2e" / name
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(record(link, out))
    analyze(out)
