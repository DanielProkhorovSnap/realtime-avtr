"""Network-free protocol and ASGI tests. The GPU check runs separately on Modal."""

import asyncio
import base64
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from realtime import gateway, session
from realtime.catalog import AVATARS, DEFAULT, VOICES
from realtime.media import BLOCK, HEADER, TICK, Blinker, Sway, Tracks, packet, pcm
from realtime.perception import describe, motion
from realtime.voice import Voice

MOTION = SimpleNamespace(frame_len=640, chunk_size=5, future_size=5, audio_shift=80)
KEY = "test-key-not-a-credential"


class Media(unittest.TestCase):
    def test_clock_and_tracks(self):
        buffer = Tracks(MOTION)
        step, delay = 5 * BLOCK, Tracks.delay
        self.assertEqual((buffer.length, buffer.step), (9720, step))
        data = np.arange(1, 200 * TICK + 1, dtype=np.float32)
        ticks = iter(data.reshape(-1, TICK))
        voice = np.linspace(-1, 1, 9720, dtype=np.float32)

        def listen(pushes):
            for _ in range(pushes):
                buffer.push(next(ticks))
            window = buffer.window(voice)
            np.testing.assert_array_equal(window[:, 0], voice)
            return window[:, 1]

        # The first window ends a little behind the live microphone.
        first = listen(10)
        end = 10 * TICK - delay
        np.testing.assert_array_equal(first, data[end - 9720 : end])
        # Ticks arrive two or three per chunk, yet windows advance exactly 200 ms.
        previous = first
        for pushes in [3, 2, 3, 2, 3, 2]:
            window = listen(pushes)
            np.testing.assert_array_equal(window[:-step], previous[step:])
            previous = window
        # A late microphone leaves silence at the end instead of shifting the window.
        late = listen(0)
        np.testing.assert_array_equal(late[:-step], previous[step:])
        self.assertFalse(late[-(buffer.end - buffer.heard) :].any())
        # After a stall the window catches up rather than trailing for the rest of the call.
        caught_up = listen(30)
        end = buffer.heard - delay
        np.testing.assert_array_equal(caught_up, data[end - 9720 : end])
        with self.assertRaises(ValueError):
            buffer.window(voice[:-1])

    def test_blinks(self):
        blinker = Blinker(np.random.default_rng(1))
        # Five minutes in uneven chunk sizes, as the renderer asks for them.
        closure = np.concatenate([blinker.next(n) for n in [5, 3, 7] * 500])
        starts = np.flatnonzero((closure[1:] > 0) & (closure[:-1] == 0)) + 1
        ends = np.flatnonzero((closure[:-1] > 0) & (closure[1:] == 0)) + 1
        gaps = np.diff(starts) / 25
        self.assertTrue(10 <= len(starts) / 5 <= 20, len(starts))  # Blinks per minute
        self.assertLessEqual(gaps.max(), 10.5)
        self.assertTrue(np.any(gaps < 0.8), "sometimes a double blink")
        self.assertGreater(gaps.std(), 1.0, "irregular, not evenly spaced")
        # Each blink closes the eyes (peak at least 0.8) and lasts 160-280 ms, also across
        # chunk boundaries; depth and length vary from blink to blink.
        peaks = [closure[a:b].max() for a, b in zip(starts, ends, strict=False)]
        lengths = (ends[: len(starts)] - starts[: len(ends)]) * 40
        self.assertGreaterEqual(min(peaks), 0.8)
        self.assertTrue(set(lengths) <= {160, 240, 280}, set(lengths))
        self.assertGreater(len(set(np.round(peaks, 2))), 5)

    def test_head_sway(self):
        sway = Sway(np.random.default_rng(2))
        angles = np.concatenate([sway.next(n) for n in [5, 3, 7] * 1000])  # 10 minutes
        self.assertTrue(np.all(np.abs(angles[0]) < 0.05))  # Starts facing the camera
        np.testing.assert_allclose(angles.std(axis=0), Sway.spread, rtol=0.3)
        # Smooth: no frame-to-frame snap, also across chunk boundaries.
        self.assertLess(np.abs(np.diff(angles, axis=0)).max(), 0.25)

    def test_wire(self):
        for invalid in [b"", b"x" * 3839, bytes(3841), "x" * 3840]:
            with self.assertRaises(ValueError):
                pcm(invalid)
        frame = np.array([-0.5, 0, 0.75, 1] * 240, np.float32)
        encoded = packet(23, 1, frame, " café", b"avc")
        self.assertEqual(HEADER.unpack_from(encoded), (23, 1, 6))
        self.assertEqual(encoded[7:13].decode(), " café")
        self.assertEqual(encoded[-3:], b"avc")
        np.testing.assert_allclose(pcm(encoded[13:-3] * 2)[:BLOCK], frame, atol=1 / 32768)

    def test_camera_estimates(self):
        self.assertIn("Smiling", describe({"mouthSmileLeft": 0.75, "mouthSmileRight": 0.8}))
        self.assertIn("Eyes closed", describe({"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.7}))
        self.assertIn("aside", describe({"eyeLookDownLeft": 0.8, "eyeLookDownRight": 0.7}))

    def test_head_motion(self):
        still = [(1, 2), (0, 1), (1, 2), (0, 2)]
        nod = [(0, 0), (1, -9), (0, 1), (1, -8), (0, 0)]
        shake = [(0, 0), (14, 1), (-12, 0), (13, 1)]
        turn = [(0, 0), (8, 0), (16, 1), (24, 0)]
        self.assertEqual(
            [motion(p) for p in (still, nod, shake, turn, nod[:3])],
            ["", "Nodding", "Shaking head", "Turning head", ""],
        )


class AsyncCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Also service thread completions in isolated runners without socket wakeups.
        loop = asyncio.get_running_loop()

        def tick():
            loop.call_later(0.01, tick)

        tick()


class Call(AsyncCase):
    async def test_stream(self):
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        ws = SimpleNamespace(recv=incoming.get, send=outgoing.put)
        speech = SimpleNamespace(
            start=AsyncMock(),
            hear=AsyncMock(),
            speak=Mock(side_effect=lambda frames, n: (np.zeros(n, np.float32), ["w"] * frames)),
            close=AsyncMock(),
            see=Mock(),
        )
        face = SimpleNamespace(
            start=lambda *a: Tracks(MOTION),
            render=lambda t, words: [
                packet(i, 2, t[i * BLOCK : (i + 1) * BLOCK, 0], w, b"jpg")
                for i, w in enumerate(words)
            ],
        )
        observer = SimpleNamespace(measure=lambda b: ("Looking aside", b))
        with (
            ThreadPoolExecutor(1) as video,
            patch("realtime.perception.Observer", return_value=observer),
        ):
            task = asyncio.create_task(
                session.stream(ws, speech, face, video, DEFAULT, "marin", None, False)
            )
            try:
                self.assertEqual(
                    json.loads(await asyncio.wait_for(outgoing.get(), 1))["mode"], "WebSocket"
                )
                await incoming.put('{"type":"camera","on":true}')
                await incoming.put(b"c\xff\xd8\xff")
                self.assertEqual(
                    json.loads(await asyncio.wait_for(outgoing.get(), 1))["text"], "Looking aside"
                )
                speech.see.assert_called_with(b"\xff\xd8\xff", "Looking aside")
                for _ in range(3):
                    await incoming.put(b"m" + bytes(TICK * 2))
                frames = [await asyncio.wait_for(outgoing.get(), 1) for _ in range(5)]
                self.assertEqual([HEADER.unpack_from(f)[0] for f in frames], list(range(5)))
                self.assertEqual(speech.hear.await_count, 3)
                speech.speak.assert_called_with(5, 9720)
                await incoming.put(b"bad")
                with self.assertRaises(ValueError):
                    await task
                speech.close.assert_awaited_once()
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_negotiate(self):
        ws = SimpleNamespace(recv=AsyncMock(return_value='{"type":"socket","h264":true}'))
        self.assertEqual(await session.negotiate(ws), (None, True))


class Realtime:
    """Stands in for the Azure OpenAI socket. join() returns once every event is handled."""

    def __init__(self):
        self.sent, self.events, self.taken = [], asyncio.Queue(), False

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def emit(self, **event):
        await self.events.put(json.dumps(event))
        await asyncio.wait_for(self.events.join(), 1)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.taken:
            self.events.task_done()
        self.taken = True
        return await self.events.get()

    async def close(self):
        pass


class Speech(AsyncCase):
    async def test_reply_pacing_captions_and_barge_in(self):
        ws = Realtime()
        voice = Voice(connect=AsyncMock(return_value=ws))
        env = {
            "AZURE_OPENAI_ENDPOINT": "https://example.test/",
            "AZURE_OPENAI_API_KEY": "test",
            "AZURE_OPENAI_DEPLOYMENT": "gpt-realtime-2.1",
        }
        with patch.dict(os.environ, env):
            await voice.start(DEFAULT, "marin")
        url = voice.connect.call_args.args[0]
        self.assertEqual(url, "wss://example.test/openai/v1/realtime?model=gpt-realtime-2.1")
        self.assertEqual(ws.sent[0]["session"]["audio"]["output"]["voice"], "marin")
        try:
            reply = np.full(6000, 8192, "<i2")  # 250 ms
            await ws.emit(type="response.output_audio_transcript.delta", item_id="a", delta=" Hi")
            audio = base64.b64encode(reply.tobytes()).decode()
            await ws.emit(type="response.output_audio.delta", item_id="a", delta=audio)
            await ws.emit(type="response.output_audio_transcript.delta", item_id="a", delta="!")
            await voice.hear(bytes(TICK * 2))
            self.assertEqual(ws.sent[-1]["type"], "input_audio_buffer.append")
            # The reply starts two frames into the chunk, so the model sees it coming. The
            # chunk plays 120 ms of it and sees the rest as look-ahead.
            window, words = voice.speak(5, 9720)
            self.assertFalse(window[:1920].any())
            np.testing.assert_array_equal(window[1920:7920], 0.25)
            self.assertFalse(window[7920:].any())
            self.assertEqual(words, ["", "", " Hi", "", ""])
            # The caller talks over the avatar: unplayed audio goes, the model keeps 120 ms.
            await ws.emit(type="input_audio_buffer.speech_started")
            self.assertEqual(
                ws.sent[-1],
                {
                    "type": "conversation.item.truncate",
                    "item_id": "a",
                    "content_index": 0,
                    "audio_end_ms": 120,
                },
            )
            await ws.emit(type="response.output_audio.delta", item_id="a", delta=audio)
            window, words = voice.speak(5, 9720)
            self.assertFalse(window.any())
            self.assertEqual(words, [""] * 5)
            # A second reply queued behind the one playing: the interruption cuts the
            # playing reply, at the position heard, and drops the queued one entirely.
            await ws.emit(type="response.output_audio.delta", item_id="b", delta=audio)
            await ws.emit(type="response.output_audio.delta", item_id="c", delta=audio)
            voice.speak(5, 9720)
            await ws.emit(type="input_audio_buffer.speech_started")
            truncate = next(
                m for m in reversed(ws.sent) if m["type"] == "conversation.item.truncate"
            )
            self.assertEqual((truncate["item_id"], truncate["audio_end_ms"]), ("b", 120))
            await ws.emit(type="response.output_audio.delta", item_id="c", delta=audio)
            window, _ = voice.speak(5, 9720)
            self.assertFalse(window.any())
            # A reply the caller talks over before any of its audio arrives is dropped, and
            # the model learns that none of it was heard.
            await ws.emit(type="response.created", response={"id": "r"})
            await ws.emit(type="input_audio_buffer.speech_started")
            await ws.emit(
                type="response.output_audio.delta", response_id="r", item_id="d", delta=audio
            )
            window, _ = voice.speak(5, 9720)
            self.assertFalse(window.any())
            truncate = next(
                m for m in reversed(ws.sent) if m["type"] == "conversation.item.truncate"
            )
            self.assertEqual((truncate["item_id"], truncate["audio_end_ms"]), ("d", 0))
            # With the camera on, each new turn starts with the latest snapshot, sent once.
            voice.see(b"jpeg", "Facing forward · Smiling · Nodding")
            await ws.emit(type="input_audio_buffer.speech_started")
            content = ws.sent[-1]["item"]["content"]
            self.assertEqual(content[0]["image_url"], "data:image/jpeg;base64,anBlZw==")
            self.assertIn("Nodding", content[1]["text"])
            sent = len(ws.sent)
            await ws.emit(type="input_audio_buffer.speech_started")
            voice.see(None)
            await ws.emit(type="input_audio_buffer.speech_started")
            self.assertEqual(len(ws.sent), sent)
        finally:
            await voice.close()


class Gateway(AsyncCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        (path / "maria.jpg").write_bytes(b"jpeg")
        self.worker = SimpleNamespace(warm=SimpleNamespace(spawn=SimpleNamespace(aio=AsyncMock())))
        self.site = gateway.website(KEY, self.worker, "web", path)

    async def request(self, path, key="", method="GET"):
        events = []

        async def send(message):
            events.append(message)

        scope = {
            "asgi": {"spec_version": "2.4"},
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"authorization", ("Bearer " + key).encode())],
        }
        await self.site(
            scope,
            AsyncMock(return_value={"type": "http.request", "body": b"", "more_body": False}),
            send,
        )
        return events[0]["status"], events[1].get("body")

    async def test_assets_and_credentials(self):
        self.assertEqual((await self.request("/"))[0], 200)
        for path in (
            "/modal_token.txt",
            "/huggingface_token.txt",
            "/../cloud.py",
            "/api/preview/all",
        ):
            self.assertEqual((await self.request(path, KEY))[0], 404)
        for path in ("/api/catalog", "/api/preview/maria"):
            self.assertEqual((await self.request(path))[0], 401)
        self.assertEqual(await self.request("/api/preview/maria", KEY), (200, b"jpeg"))
        code, data = await self.request("/api/catalog", KEY)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["avatars"], AVATARS)
        self.assertTrue(set(AVATARS.values()) <= set(VOICES))

    async def test_warm(self):
        spawn = self.worker.warm.spawn.aio
        self.assertEqual((await self.request("/api/warm", "other", "POST"))[0], 401)
        self.assertEqual((await self.request("/api/warm", KEY))[0], 404)
        spawn.assert_not_called()
        self.assertEqual((await self.request("/api/warm", KEY, "POST"))[0], 202)
        spawn.assert_awaited_once()

    async def socket(self, key, avatar):
        events = []
        first = {"key": key, "avatar": avatar, "voice": "marin"}
        incoming = asyncio.Queue()
        await incoming.put({"type": "websocket.connect"})
        await incoming.put({"type": "websocket.receive", "text": json.dumps(first)})

        async def send(message):
            events.append(message)

        await self.site(
            {"type": "websocket", "path": "/session", "query_string": b"", "headers": []},
            incoming.get,
            send,
        )
        return events

    async def test_admission(self):
        with patch.object(gateway, "allocate", new_callable=AsyncMock) as worker:
            self.assertEqual((await self.socket("other", DEFAULT))[-1]["code"], 4003)
            self.assertEqual((await self.socket(KEY, "../x"))[-1]["code"], 4004)
            worker.assert_not_called()
            worker.return_value = {"url": "wss://example.test", "ticket": "one-off"}
            events = await self.socket(KEY, DEFAULT)
            worker.assert_awaited_once()
            self.assertEqual(json.loads(events[1]["text"]), worker.return_value)


if __name__ == "__main__":
    unittest.main()
