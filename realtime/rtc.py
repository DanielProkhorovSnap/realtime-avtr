"""Direct WebRTC with Opus and video tracks. The same 40ms clock drives both senders."""

import asyncio
import os
from fractions import Fraction

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)

from .media import BLOCK, RATE, TICK


class Output(MediaStreamTrack):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.frames = asyncio.Queue(12)

    async def recv(self):
        return await self.frames.get()


class Peer:
    def __init__(self):
        ice = [RTCIceServer(urls="stun:stun.l.google.com:19302")]
        if os.getenv("TURN_URL"):
            ice.append(
                RTCIceServer(
                    urls=os.environ["TURN_URL"],
                    username=os.getenv("TURN_USERNAME"),
                    credential=os.getenv("TURN_CREDENTIAL"),
                )
            )
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=ice))
        self.audio, self.video = Output("audio"), Output("video")
        self.index = 0
        self.next_time = 0.0

    async def answer(self, sdp):
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        self.pc.addTrack(self.audio)
        self.pc.addTrack(self.video)
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        return self.pc.localDescription.sdp

    async def receive(self, mic, camera):
        async def read(track):
            if track.kind == "audio":
                resample = av.AudioResampler(
                    format="s16", layout="mono", rate=RATE, frame_size=TICK
                )
                while True:
                    for part in resample.resample(await track.recv()):
                        await mic.put(part.to_ndarray().tobytes())
            else:
                last = 0
                while True:
                    frame = await track.recv()
                    now = asyncio.get_running_loop().time()
                    if now - last > 0.24:
                        camera(frame)
                        last = now

        async with asyncio.TaskGroup() as group:
            for receiver in self.pc.getReceivers():
                if receiver.track is not None:
                    group.create_task(read(receiver.track))

    async def send(self, image, samples):
        loop = asyncio.get_running_loop()
        if self.next_time < loop.time() - 0.16:
            self.next_time = loop.time() + 0.04
        await asyncio.sleep(max(0, self.next_time - loop.time()))
        self.next_time += 0.04
        video = av.VideoFrame.from_ndarray(image, format="yuv420p")
        video.pts, video.time_base = self.index, Fraction(1, 25)
        sound = np.clip(samples * 32768, -32768, 32767).astype("<i2")
        # WebRTC Opus is packetized at 20 ms, two audio frames per video frame.
        for offset in (0, BLOCK // 2):
            audio = av.AudioFrame.from_ndarray(
                sound[None, offset : offset + BLOCK // 2], format="s16", layout="mono"
            )
            audio.sample_rate, audio.time_base = RATE, Fraction(1, RATE)
            audio.pts = self.index * BLOCK + offset
            await self.audio.frames.put(audio)
        await self.video.frames.put(video)
        self.index += 1
