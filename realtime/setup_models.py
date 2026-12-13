"""Only the CPU download job receives the Hugging Face secret."""

import subprocess
import sys
import urllib.request

from .catalog import AVATARS, BACKGROUND, CUSTOM, DEFAULT, PREVIEWS, ROOT


def download():
    from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager

    manager = get_artifact_manager()
    manager.ensure_all_artifacts()
    for name in AVATARS:
        stock = manager.get_artifact_path("reference_frames") / (name + ".png")
        if not stock.is_file() and not (CUSTOM / (name + ".png")).is_file():
            raise FileNotFoundError(f"Missing portrait for avatar {name}")
    if not (manager.get_artifact_path("backgrounds") / (BACKGROUND + ".png")).is_file():
        raise FileNotFoundError(BACKGROUND)
    task = ROOT / "face_landmarker.task"
    if not task.exists():
        url = (
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task"
        )
        tmp = task.with_suffix(".partial")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(task)


def compile_engines(force):
    from avtr1_renderer.artifact_configs import latest
    from avtr1_renderer.avtr1_artifact_manager import get_storage_root, get_trt_engine_path

    outputs = [get_trt_engine_path(k) for k in latest.TRT_ENGINES]
    outputs.append(get_storage_root() / "avtr1_normalizer.safetensors")
    if force or not all(p.is_file() and p.stat().st_size for p in outputs):
        subprocess.run([sys.executable, "/opt/avatar/scripts/build_engines.py"], check=True)


def smoke():
    import time

    import av
    import numpy as np
    import soundfile as sf
    import soxr
    import torch

    from .media import BLOCK, HEADER, RATE, TICK, Encoder
    from .models import Face
    from .perception import Observer

    observer = Observer()
    face = Face()
    face.previews()
    observer.measure((PREVIEWS / (DEFAULT + ".jpg")).read_bytes())
    observer.detector.close()
    tracks = face.start(DEFAULT, True)
    # Drive the speaking track with AVTR-1's bundled example speech, then silence.
    # The Realtime voice is remote, so the GPU check covers rendering and encoding.
    speech, rate = sf.read("/opt/avatar/example/speaker_1.ogg", dtype="float32", always_2d=True)
    clip = soxr.resample(speech.mean(axis=1), rate, RATE)[: RATE * 6]
    voice = np.zeros(125 * TICK + tracks.length, dtype=np.float32)
    voice[: len(clip)] = clip
    silence = np.zeros(TICK, dtype=np.float32)
    count = 0
    decoded = 0
    decoder = av.CodecContext.create("h264", "r")
    start = time.monotonic()
    for position in range(0, 125 * TICK, tracks.step):
        for _ in range(tracks.step // TICK + (position // tracks.step) % 2):
            tracks.push(silence)  # 2 or 3 ticks per chunk, as in a call
        window = tracks.window(voice[position : position + tracks.length])
        packets = face.render(window, [""] * tracks.frames)
        for payload in packets:
            index, _, size = HEADER.unpack_from(payload)
            if index != count:
                raise RuntimeError("Video out of sequence")
            video = payload[HEADER.size + size + 2 * BLOCK :]
            decoded += len(decoder.decode(av.Packet(video)))
            count += 1
    decoded += len(decoder.decode(None))
    if count < 230 or decoded != count:
        raise RuntimeError(f"GPU check failed: {count} encoded, {decoded} decoded")
    print(
        f"{count} frames in {time.monotonic() - start:.2f}s (serial check), "
        f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak PyTorch allocation"
    )
    # Also verify the fallback JPEG encoder.
    test = np.full((1080, 1280), 128, np.uint8)
    Encoder(False).encode(test, np.zeros(960), "")
