"""One private, ephemeral media endpoint for one call on a GPU."""

import asyncio
import hmac
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from .media import RATE, TICK, pcm
from .voice import Voice

log = logging.getLogger(__name__)


async def send(ws, **event):
    await ws.send(json.dumps(event))


async def negotiate(ws):
    """Offer WebRTC first. A blocked UDP route must not prevent a call."""
    peer = None
    try:
        req = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if req.get("type") == "offer":
            try:
                from .rtc import Peer

                peer = Peer()
                answer = await asyncio.wait_for(peer.answer(req["sdp"]), 10)
                await send(ws, type="answer", sdp=answer)
            except Exception:
                log.warning("ICE negotiation unavailable", exc_info=True)
                await send(ws, type="fallback")
            req = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if (
            req.get("type") == "rtc"
            and peer
            and peer.pc.connectionState in ("connecting", "connected")
        ):
            active, peer = peer, None
            return active, None
        if req.get("type") != "socket":
            raise ValueError("Invalid media selection")
        return None, bool(req.get("h264"))
    finally:
        if peer:
            await peer.pc.close()


async def stream(ws, speech, face, face_pool, avatar, voice, peer, h264):
    loop = asyncio.get_running_loop()
    mic = asyncio.Queue(10)
    windows = asyncio.Queue(2)
    rendered = asyncio.Queue(2)
    camera = asyncio.Queue(1)
    camera_enabled = False

    def observe(frame):
        if camera_enabled and not camera.full():
            camera.put_nowait(frame)

    async def controls():
        nonlocal camera_enabled
        while True:
            message = await ws.recv()
            if isinstance(message, str):
                req = json.loads(message)
                if req.get("type") == "camera":
                    camera_enabled = req.get("on") is True
                    if not camera_enabled:
                        speech.see(None)
                elif req.get("type") == "ping":
                    await send(ws, type="pong")
            elif not peer and message[:1] == b"m" and len(message) == 1 + TICK * 2:
                await mic.put(message[1:])
            elif not peer and message[:3] == b"c\xff\xd8" and len(message) < 100000:
                observe(message[1:])
            else:
                raise ValueError("Bad media packet")

    async def vision():
        from .perception import Observer

        observer = None
        try:
            while True:
                frame = await camera.get()
                if observer is None:
                    observer = await asyncio.to_thread(Observer)
                status, jpeg = await asyncio.to_thread(observer.measure, frame)
                if camera_enabled:
                    speech.see(jpeg, status)
                    await send(ws, type="vision", text=status)
                del frame
        except Exception:
            log.exception("Camera analysis unavailable")
            await send(ws, type="vision", text="Analysis unavailable")
            await asyncio.Future()

    async def speak():
        while True:
            raw = await asyncio.wait_for(mic.get(), 15)
            await speech.hear(raw)
            tracks.push(pcm(raw))

    async def pace():
        # Start a chunk every 200 ms of wall time. Following the 80 ms microphone ticks
        # instead alternates 160 and 240 ms, which makes the video stutter.
        period = tracks.step / RATE
        due = loop.time()
        while True:
            due = max(due + period, loop.time() - period)
            await asyncio.sleep(due - loop.time())
            voice, words = speech.speak(tracks.frames, tracks.length)
            await asyncio.wait_for(windows.put((tracks.window(voice), words)), 2)

    async def render():
        while True:
            pair = await windows.get()
            packets = await loop.run_in_executor(face_pool, face.render, *pair)
            await asyncio.wait_for(rendered.put(packets), 2)

    async def publish():
        # Pace the previous batch while the GPU generates the next five frames.
        while True:
            for packet in await rendered.get():
                if peer:
                    image, samples, word = packet
                    await asyncio.wait_for(peer.send(image, samples), 3)
                    if word:
                        await send(ws, type="caption", text=word)
                else:
                    await asyncio.wait_for(ws.send(packet), 3)

    tasks = []
    try:
        _, tracks = await asyncio.gather(
            speech.start(avatar, voice),
            loop.run_in_executor(face_pool, face.start, avatar, h264),
        )
        await send(ws, type="ready", mode="WebRTC" if peer else "WebSocket")
        tasks = [
            asyncio.create_task(fn()) for fn in (controls, vision, speak, pace, render, publish)
        ]
        if peer:
            tasks.append(asyncio.create_task(peer.receive(mic, observe)))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await speech.close()


class Runtime:
    def __init__(self):
        from .models import Face

        self.face_pool = ThreadPoolExecutor(max_workers=1)
        self.face = self.face_pool.submit(Face).result()

    async def run(self, queue, ticket, avatar, voice):
        import modal
        from websockets.asyncio.server import serve
        from websockets.exceptions import ConnectionClosed

        connected, finished = asyncio.Event(), asyncio.Event()

        async def handle(ws):
            try:
                key = await asyncio.wait_for(ws.recv(), 8)
            except (TimeoutError, ConnectionClosed):
                return
            if (
                connected.is_set()
                or not isinstance(key, str)
                or not hmac.compare_digest(key.encode(), ticket.encode())
            ):
                await ws.close(4003)
                return
            connected.set()
            peer = None
            try:
                await send(ws, type="negotiate")
                peer, h264 = await negotiate(ws)
                await asyncio.wait_for(
                    stream(
                        ws,
                        Voice(),
                        self.face,
                        self.face_pool,
                        avatar,
                        voice,
                        peer,
                        h264,
                    ),
                    1800,
                )
            except ConnectionClosed:
                pass
            except TimeoutError:
                await ws.close(4008, "Session timed out")
            except Exception:
                log.exception("Call ended unexpectedly")
                await ws.close(4011, "Media processing failed")
            finally:
                finished.set()
                if peer:
                    await peer.pc.close()

        async with (
            serve(
                handle,
                "0.0.0.0",
                8765,
                compression=None,
                max_size=128000,
                max_queue=12,
                close_timeout=2,
            ),
            modal.forward.aio(8765) as tunnel,
        ):
            await queue.put.aio(tunnel.url.replace("https://", "wss://", 1))
            try:
                await asyncio.wait_for(connected.wait(), 35)
            except TimeoutError:
                return
            await finished.wait()
