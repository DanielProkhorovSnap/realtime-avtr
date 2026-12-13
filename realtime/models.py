"""CUDA inference for AVTR-1 on a single-thread executor. Speech runs in Azure OpenAI."""

import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import soxr
import torch

from .catalog import AVATARS, BACKGROUND, CUSTOM, PREVIEWS
from .media import BLOCK, RATE, Blinker, Encoder, Sway, Tracks, jpeg

# AVTR-1 never closes the eyes, so blinks are added to its motion: these LivePortrait
# expression coordinates (keypoint * 3 + y axis) close both lids. Measured with
# MediaPipe on rendered frames: keypoints 13 and 16 also squeeze the eyes and lower
# the brows, so only 11 and 15 are used. Neither moves the mouth.
EYELIDS = {11 * 3 + 1: 1, 15 * 3 + 1: 1}
BLINK_DEPTH = 0.025
# AVTR-1 barely moves some portraits' lips: driven by the same motion as a stock
# avatar, Lena's mouth opened about 8x less (MediaPipe jawOpen). Her lip motion is
# scaled up around her resting expression. Only LivePortrait's lip keypoints are
# scaled, so the eyes keep their natural motion.
LIP_KEYPOINTS = (6, 12, 14, 17, 19, 20)
LIP_GAIN = {"lena": 1.2}  # Higher gains looked exaggerated: pinched, abrupt mouth shapes
# AVTR-1's mouth leads its voice. Recorded end-to-end calls judged the lips 80 ms early
# with no delay and 40 ms late with three frames, so images are shown two frames (80 ms)
# after they are rendered.
LIP_LAG = 2


def turns(degrees):
    """Rotation matrices (N, 3, 3) for (yaw, pitch, roll) rows in degrees."""
    yaw, pitch, roll = np.radians(np.asarray(degrees, dtype=np.float64)).T
    cy, sy, cp, sp, cr, sr = (
        np.cos(yaw),
        np.sin(yaw),
        np.cos(pitch),
        np.sin(pitch),
        np.cos(roll),
        np.sin(roll),
    )
    one, zero = np.ones_like(yaw), np.zeros_like(yaw)
    ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(-1, 3, 3)
    rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], -1).reshape(-1, 3, 3)
    rz = np.stack([cr, -sr, zero, sr, cr, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


class Face:
    @torch.no_grad()
    def __init__(self):
        from avtr1_renderer.avtr1_artifact_manager import get_artifact_manager
        from avtr1_renderer.pipeline import Pipeline
        from avtr1_renderer.types import RenderOptions

        # AVTR-1 loads every portrait from one directory: link the official reference
        # frames and the project's own portraits side by side.
        manager = get_artifact_manager()
        portraits = Path(tempfile.mkdtemp(prefix="portraits-"))
        stock = manager.get_artifact_path("reference_frames")
        for path in [*stock.glob("*.png"), *CUSTOM.glob("*.png")]:
            (portraits / path.name).symlink_to(path)
        backgrounds = manager.get_artifact_path("backgrounds")
        self.pipeline, self.registry = Pipeline.from_artifacts(
            avatar_ids=list(AVATARS),
            portraits_dir=portraits,
            background_paths={BACKGROUND: backgrounds / (BACKGROUND + ".png")},
        )
        self.options = RenderOptions(pixel_format="yuv_i420", bg_id=BACKGROUND, stream_frames=False)
        self.motion = self.pipeline._motion_generator
        self._add_life()

    def _add_life(self):
        """Blinks and a slow head sway on top of AVTR-1's motion, which has neither."""
        from avtr1_renderer.components.liveportrait.motion_stitch import MotionFrame
        from avtr1_renderer.constants import LIPSYNC_COORDS

        index = {coord: i for i, coord in enumerate(LIPSYNC_COORDS)}
        eyelids = torch.zeros(len(LIPSYNC_COORDS), device="cuda")
        for coord, sign in EYELIDS.items():
            eyelids[index[coord]] = sign * BLINK_DEPTH
        lips = torch.tensor(
            [i for coord, i in index.items() if coord // 3 in LIP_KEYPOINTS], device="cuda"
        )
        generate = self.motion.generate_chunk

        def lively(*args, **kwargs):
            motions, state = generate(*args, **kwargs)
            n, exp = motions.exp.shape[0], motions.exp
            if self.lip_gain != 1:
                rest = self.avatar.kp_info.exp.flatten()[list(LIPSYNC_COORDS)].to(exp.dtype)
                exp = exp.clone()
                exp[:, lips] = rest[lips] + self.lip_gain * (exp[:, lips] - rest[lips])
            closing = torch.as_tensor(self.blinker.next(n), device=eyelids.device)[:, None]
            sway = torch.as_tensor(turns(self.sway.next(n)), device=motions.R.device)
            return MotionFrame(
                R=motions.R @ sway.to(motions.R.dtype),
                exp=exp + (closing * eyelids).to(exp.dtype),
            ), state

        self.motion.generate_chunk = lively

    def start(self, avatar, h264):
        self.avatar = self.registry[avatar]
        self.lip_gain = LIP_GAIN.get(avatar, 1)
        self.state = None
        self.blinker = Blinker()
        self.sway = Sway()
        self.lagged = deque()
        self.encoder = None if h264 is None else Encoder(h264)
        return Tracks(self.motion)

    @torch.no_grad()
    def frames(self, speech, listen):
        from avtr1_renderer.types import Chunk

        self.state, frames = self.pipeline.process_chunk(
            self.avatar, Chunk(audio_speech=speech, audio_listen=listen), self.state, self.options
        )
        return [f.data for f in frames]

    def render(self, tracks, words):
        # Both AVTR tracks share a sample clock. Preserve the 24 kHz voice for playback.
        audio = soxr.resample(tracks, RATE, 16000, quality="HQ").clip(-1, 1)
        images = self.frames(*np.ascontiguousarray(audio.T))
        if len(images) != len(words):
            raise RuntimeError("Audio and video windows disagree")
        out = []
        for i, frame in enumerate(images):
            # Hold images back by LIP_LAG frames; the first image covers the gap at the start.
            self.lagged.append(frame)
            frame = self.lagged.popleft() if len(self.lagged) > LIP_LAG else self.lagged[0]
            sound = tracks[i * BLOCK : (i + 1) * BLOCK, 0]
            args = (frame, sound, words[i])
            out.append(self.encoder.encode(*args) if self.encoder else args)
        return out

    def previews(self):
        PREVIEWS.mkdir(parents=True, exist_ok=True)
        for name in self.registry:
            tracks = self.start(name, False)
            silence = np.zeros(tracks.length * 2 // 3, np.float32)
            frame = self.frames(silence, silence)[0]
            (PREVIEWS / (name + ".jpg")).write_bytes(jpeg(frame, 1280))
            (PREVIEWS / (name + "-small.jpg")).write_bytes(jpeg(frame, 320))
