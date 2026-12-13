"""Azure OpenAI Realtime speech: the caller's microphone goes in, the avatar's voice comes out."""

import asyncio
import base64
import json
import logging
import os
from collections import deque
from urllib.parse import quote

import numpy as np

from .media import BLOCK, RATE

log = logging.getLogger(__name__)


class Voice:
    """One Realtime session per call. Reply audio arrives faster than real time and waits
    in a queue. Each render chunk takes the audio that is due and peeks at the rest as
    real look-ahead, so the avatar speaks without waiting for future audio to play out.
    """

    def __init__(self, connect=None):
        self.connect = connect
        self.ws = self.listener = None
        self.queued = bytearray()  # PCM16 reply audio not yet played
        self.received = self.played = 0  # Reply samples received and played so far
        self.captions = deque()  # (sample position, text)
        self.item = None  # Newest reply item received
        self.started = None  # Last reply item whose playback has begun
        self.response = None  # Newest reply being generated
        self.cut = set()  # Interrupted replies and reply items whose late audio is dropped
        self.items = []  # (reply item, its first sample) not yet interrupted, oldest first
        self.view = self.shown = None  # Latest (camera JPEG, estimate) and the last one sent

    async def start(self, avatar, voice):
        connect = self.connect
        if connect is None:
            from websockets.asyncio.client import connect
        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/").replace("https://", "wss://", 1)
        model = quote(os.environ["AZURE_OPENAI_DEPLOYMENT"], safe="")
        self.ws = await connect(
            f"{endpoint}/openai/v1/realtime?model={model}",
            additional_headers={"api-key": os.environ["AZURE_OPENAI_API_KEY"]},
            max_size=None,
        )
        audio = {"type": "audio/pcm", "rate": RATE}
        await self.send(
            type="session.update",
            session={
                "type": "realtime",
                "instructions": (
                    f"Your name is {avatar.title()}. You are a warm, lively person on a casual "
                    "video call with a friend, not an assistant reading text. Your face is animated "
                    "from your voice, so speak expressively: vary your pace, pitch and energy, "
                    "and let real emotion come through. Laugh softly when something is funny, and "
                    "sound surprised, curious, sympathetic or excited when it fits. Talk like a "
                    "person, not a script, with a small sound only where a person would make one: "
                    "'oh' when the caller tells you something new or surprising, 'hmm' or 'well' "
                    "right before you weigh options or gently disagree, and now and then a quick "
                    "'uh' or 'um' in the middle of a sentence, just before you name a specific "
                    "place or thing. Use such a sound in about one reply in three, at most one per "
                    "reply, and vary it: never the same sound in two replies in a row, and most "
                    "replies start straight with the content. Never stack openers such as 'nice' "
                    "or 'perfect' in front of a sound. "
                    "The sound leads straight into your actual answer in the same breath and never "
                    "replaces it or buys time. Keep them "
                    "short and voiced, never sighs, breaths or drawn-out sounds, which your face "
                    "cannot show. Answer straight away with the actual "
                    "content, and never announce what you are about to do, such as 'let me think' "
                    "or 'let's pick a few'. Keep replies short, one to "
                    "three sentences, and sometimes ask something back. Never use lists, "
                    "headings, symbols or emojis. While the caller's camera is on, each of their "
                    "turns starts with a camera snapshot and an estimate of their gaze, "
                    "expression and head movement, such as nodding. Use it the way a person on "
                    "a video call would: react when it matters, such as a smile, a nod, a "
                    "gesture or something they hold up, without describing them all the time. "
                    "The estimate can be wrong; trust the picture. Without a snapshot the "
                    "camera is off, so never claim to see them. When the caller has been quiet "
                    "for a while, you speak first, like a friend would in a pause: pick up an "
                    "earlier thread, share a small thought or story of your own, ask an easy "
                    "question, or react to what you see. Keep it light and short and vary it "
                    "every time. Never ask whether they are still there or say you cannot hear "
                    "them, and do not pressure them to answer."
                ),
                "output_modalities": ["audio"],
                # Small talk needs little reasoning; higher efforts add spoken preambles
                # ("let me weigh the options") and delay the reply.
                "reasoning": {"effort": "minimal"},
                "audio": {
                    "input": {
                        "format": audio,
                        "noise_reduction": {"type": "near_field"},
                        # Reply after 300 ms of silence: about 0.4 s sooner than
                        # semantic detection, at the cost of answering some mid-sentence
                        # pauses. Speaking again interrupts that reply. After 7 s of
                        # silence following her reply, she keeps the conversation going.
                        "turn_detection": {
                            "type": "server_vad",
                            "silence_duration_ms": 300,
                            "prefix_padding_ms": 200,
                            "idle_timeout_ms": 7000,
                        },
                    },
                    "output": {"format": audio, "voice": voice},
                },
            },
        )
        # Answer the call the way a person would, instead of waiting in silence.
        await self.send(
            type="response.create",
            response={
                "instructions": "Greet the caller warmly in one short sentence, the way you "
                "would when a friend's video call connects."
            },
        )
        self.listener = asyncio.create_task(self.listen())

    async def send(self, **event):
        await self.ws.send(json.dumps(event))

    async def listen(self):
        async for message in self.ws:
            event = json.loads(message)
            kind = event["type"]
            if kind == "response.created":
                self.response = event["response"]["id"]
            elif kind == "response.output_audio.delta" and event["item_id"] not in self.cut:
                if event.get("response_id") in self.cut:
                    # The caller spoke again before any of this reply arrived: it is stale.
                    self.cut.add(event["item_id"])
                    await self.send(
                        type="conversation.item.truncate",
                        item_id=event["item_id"],
                        content_index=0,
                        audio_end_ms=0,
                    )
                    continue
                if event["item_id"] != self.item:
                    self.item = event["item_id"]
                    self.items.append((self.item, self.received))
                data = base64.b64decode(event["delta"])
                self.queued += data
                self.received += len(data) // 2
            elif kind == "response.output_audio_transcript.delta":
                if self.cut.isdisjoint((event.get("item_id"), event.get("response_id"))):
                    self.captions.append((self.received, event["delta"]))
            elif kind == "input_audio_buffer.speech_started":
                await self.interrupt()
                await self.show()
            elif kind == "input_audio_buffer.timeout_triggered":
                await self.show()  # Let a remark during a pause use the current picture
            elif kind == "error":
                # Request-level errors, such as a late truncate, leave the session usable.
                log.warning("Realtime API: %s", event["error"].get("message"))

    async def interrupt(self):
        """The caller started talking. Drop unplayed audio and keep what they heard.

        Replies queue up behind each other, so the reply being played is the last one
        whose first sample has been played, not necessarily the newest.
        """
        if self.response:
            self.cut.add(self.response)
        if not self.items:
            return
        self.cut.update(item for item, _ in self.items)
        playing = [(item, start) for item, start in self.items if start < self.played]
        if self.queued and playing:
            item, start = playing[-1]
            await self.send(
                type="conversation.item.truncate",
                item_id=item,
                content_index=0,
                audio_end_ms=(self.played - start) * 1000 // RATE,
            )
        self.received -= len(self.queued) // 2
        self.queued.clear()
        self.captions.clear()
        self.items.clear()

    def see(self, jpeg, status=""):
        self.view = (jpeg, status) if jpeg else None

    async def show(self):
        """Put the caller's current look ahead of the turn they just started."""
        if self.view is None or self.view is self.shown:
            return
        self.shown = self.view
        jpeg, status = self.view
        image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        await self.send(
            type="conversation.item.create",
            item={
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": image},
                    {"type": "input_text", "text": f"[Camera snapshot. Estimate: {status}]"},
                ],
            },
        )

    async def hear(self, raw):
        if self.listener.done():
            self.listener.result()
            raise ConnectionError("The Realtime session closed")
        await self.send(type="input_audio_buffer.append", audio=base64.b64encode(raw).decode())

    lead = 2 * BLOCK  # Silence before a reply, so the lips can open into the first word

    def speak(self, frames, length):
        """Play the next frames of reply audio. Return length samples with look-ahead, and
        the caption text due with each frame."""
        lead = 0
        starting = next((item for item, start in self.items if start == self.played), None)
        if self.queued and starting not in (None, self.started):
            # A reply begins here. Start it two frames into the chunk: the model then sees
            # the speech coming and opens the mouth on time instead of a frame late.
            self.started, lead = starting, self.lead
        window = np.zeros(length, np.float32)
        queued = self.queued[: (length - lead) * 2]
        window[lead : lead + len(queued) // 2] = np.frombuffer(queued, "<i2") / 32768
        played = min(len(self.queued) // 2, frames * BLOCK - lead)
        del self.queued[: played * 2]
        words = []
        for frame in range(1, frames + 1):
            if frame * BLOCK <= lead:
                words.append("")
                continue
            end = self.played + min(played, frame * BLOCK - lead)
            text = []
            while self.captions and self.captions[0][0] <= end:
                text.append(self.captions.popleft()[1])
            words.append("".join(text))
        self.played += played
        return window, words

    async def close(self):
        if self.listener:
            self.listener.cancel()
            await asyncio.gather(self.listener, return_exceptions=True)
        if self.ws:
            await self.ws.close()
