# Realtime Avtr

A real-time video call with a custom AI avatar, built on the open-weights [AVTR‑1](https://github.com/avaturn-live/avtr-1) model and developed with GPT-6.3 Astra as an automated critic. The idea came from the real-time avatars of [Nuance Labs](https://app.nuancelabs.ai).

https://github.com/user-attachments/assets/827e1e8e-59a8-43db-8df3-f9b6a1d66043

*An unedited call with Lena (81 s, with sound; full quality in [`media/lena-demo.mp4`](media/lena-demo.mp4)). The caller's voice is synthetic. Lena's replies, voice and face are generated live, her face on one NVIDIA L40S on Modal.*

## How it was built: an AI critic in the loop

A script calls the avatar through a real browser and records exactly what a caller sees and hears (`tests/e2e/call.py`, `tests/e2e/conversation.py`). GPT-6.3 Astra watches the recording with its sound and writes a timestamped review: the lip-sync offset in milliseconds, missed mouth movements, blinking and head motion (`tests/e2e/judge.sh`). The coding agent fixes the cause, redeploys and calls again. Among the critic's findings: the lips running 80 ms ahead of the voice, a reply opening with "Ah" that got no mouth movement for 640 ms, and the test recorder itself dropping to 5 fps.

In the call above, Lena starts replying 1.6–1.9 s after the caller's last word and stops 0.7 s after being interrupted. Astra rated it 6/10 for lip sync and 5/10 for naturalness.

## The app

A one-person video call with an AVTR‑1 avatar. Lena, a custom AI-generated portrait in `portraits/`, is the default. Select the name in the lower left to choose among 19 avatars: Lena and AVTR‑1's 18 stock avatars. The avatar talks through Azure OpenAI Realtime (`gpt-realtime-2.1` by default). Settings offers its ten voices, such as Marin, Cedar and Shimmer.

## Launch from this folder

Use a machine with internet access, [uv](https://docs.astral.sh/uv/), and a Modal account with GPU access. No local GPU is needed. The first run downloads weights and rents an L40S to compile and check the engines. Calls use one L40S for the face renderer, preferably within 2,500 km of Frankfurt, near the Azure deployment. That placement costs 1.5x. If no L40S is free there, Modal starts one farther away at a lower rate instead of making the call wait. Opening the call page starts the worker so the renderer is loaded by the time you press **Start call**. The worker stays up for five idle minutes after the page or a call last used it. Persistent weight storage and network traffic can also incur charges.

1. Make sure the Hugging Face account has access to [AVTR‑1](https://huggingface.co/avaturn-live/avtr-1). Review the model's conditions when prompted. A fine-grained token needs permission to read the gated model and [Ditto](https://huggingface.co/digital-avatar/ditto-talkinghead).
2. Put the Hugging Face read token in `huggingface_token.txt` beside the launcher, or set `HF_TOKEN`. Git ignores the token files.
3. The launcher pairs the ID in `modal_token.txt` with the matching secret in your Modal profile. You can also use `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` or an authenticated default Modal profile. To configure one on another machine, run `uvx --from modal==1.7.0 modal setup`.
4. Deploy a Realtime model in an Azure OpenAI resource, named `gpt-realtime-2.1` unless you set `AZURE_OPENAI_DEPLOYMENT`. The mini model measured slower (median 0.58 s versus 0.46 s to first audio) and is only offered with global processing, and sign in with `az login`. The launcher finds the resource that has the deployment and passes its endpoint and key to the GPU worker as a Modal secret. Alternatively, set `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`. Azure bills Realtime audio per token while the avatar listens and speaks.
5. Run the following command and open the **full private link** printed on success. Keep the link private. Anyone who has it can run a billed session.

    uv run --python 3.12 launch.py

To check access first without starting a GPU, add `--check`. To reuse a previously prepared volume after an app-only change, add `--deploy-only`. To force engine compilation, add `--rebuild`. The launcher rotates the link on deployment unless you supply a stable, high-entropy `AVTR_KEY`.

The app is named `realtime-avtr`. Stop it from the [Modal dashboard](https://modal.com/apps) or run `uvx --from modal==1.7.0 modal app stop realtime-avtr`. The separate `realtime-avtr-l40s-v1` volume retains weights and L40S engines for future deployments. Changing `GPU` in `cloud.py` selects a fresh volume, because TensorRT engines only load on the GPU model that built them.

## Use the call

- Allow microphone access and choose **Start call**. If the page was not open long enough to warm the worker, the call waits while it loads the renderer. The avatar greets you once the status reads **Live**. You can interrupt it at any time. Headphones help prevent echo.
- The microphone button mutes your voice. The speaker button silences playback. CC shows the transcript of the avatar's speech.
- The camera starts off. Before a call the preview is local. During a call, enabling the camera sends video to the worker. MediaPipe estimates your gaze, expression and head movement, such as nodding or shaking your head, and shows the estimate on your video tile. When you start speaking, the voice model receives your latest camera frame with that estimate, so it can react to what it sees. It sees a snapshot per turn, not continuous video, and it does not speak up on its own when you only move.
- Ending the call stops capture. The app does not record media. Each session has a 30-minute cap. The deployment admits one active GPU session at a time.
- For a local hardware check, open `web/index.html` in a browser or run `python3 -m http.server 8080 --bind 127.0.0.1 --directory web` and visit [localhost](http://127.0.0.1:8080/). Use **Device test** for microphone levels or turn on the camera. The unconnected page cannot load gated previews or produce AI replies. Serve only the web subdirectory.

## What runs where

| Component | Role |
| --- | --- |
| Python launcher | Checks access without printing tokens. The CPU download job receives the Hugging Face token as a Modal secret. |
| Preparation | Caches the upstream artifacts, including the official reference frames and Ditto face models. Builds TensorRT engines on the target GPU and renders each preview with the same renderer used in calls. |
| CPU website | Checks the private link before serving previews or allocating a worker. A one-use ticket connects the browser to the media session. |
| WebRTC | Direct browser-to-worker peer connection with aiortc and encrypted audio and video tracks. No LiveKit service is required. |
| Azure OpenAI Realtime | The worker streams 24 kHz mono microphone audio to the deployment and receives the reply in the selected voice. Server turn detection replies after 300 ms of silence. That is about 0.4 s faster than semantic detection, but a mid-sentence pause can trigger a reply that your next words interrupt. Near-field noise reduction cleans the microphone audio first. If you stay quiet for 7 seconds after a reply, the avatar keeps the conversation going with a short remark or question, using the current camera picture when the camera is on. Captions follow the reply's audio position. When you interrupt, unplayed audio is dropped and the model's memory is cut to what you heard. |
| AVTR‑1 | Converts both tracks to 16 kHz. A steady 200 ms clock starts each five-frame chunk at 25 fps, so frames leave at an even pace even though the microphone arrives in 80 ms ticks. The speaking track takes the reply audio that is due, plus 205 ms of look-ahead from the reply that is already queued, so the avatar's voice never waits for future audio. The listening track is cut at exact chunk boundaries 120 ms behind the live microphone. Consecutive windows stay contiguous, which keeps motion smooth across chunks. AVTR‑1 never closes the eyes on its own, so the renderer adds a 240 ms blink every 2.5–6 s to the model's eye keypoints. A slow, continuous head sway of about two degrees runs on top of the model's head pose, so she never freezes and never jumps between speaking and listening. Each reply starts two frames into a chunk, so the model sees the first word coming and opens the lips on time. Images are shown two frames (80 ms) after they are rendered, because AVTR‑1's mouth leads its voice by about that much. Some portraits barely articulate: driven by the same motion as a stock avatar, Lena's mouth opened about 8× less. `LIP_GAIN` in `realtime/models.py` scales lip keypoint motion around the resting expression per avatar. Lena uses 1.2. Higher gains opened the mouth wider but looked pinched and abrupt. |
| MediaPipe | A separate CPU task samples the enabled camera up to four times a second. Gaze, expression and head-movement estimates are heuristic. Head movement comes from the face pose over the last two seconds. At the start of each of your turns, the latest frame and estimate go to the Realtime model as an image item, at roughly 200 image tokens each. |
| Return path | Audio and video share a media clock. If ICE fails, a TLS WebSocket carries PCM, H.264 or JPEG frames, captions and optional sampled camera images. The browser shows each frame when its audio is heard, allowing for the audio device's output latency, which is large on Bluetooth. The H.264 stream uses Constrained Baseline at 2.5 Mbps, which every browser decoder supports. Keyframes are capped in size and sent only every 10 s, because the socket never loses data. |

The browser and worker use STUN to try a direct route. On networks where that fails, calls use the WebSocket fallback. For networks that need a relay, for example Cloudflare Realtime TURN, supply `TURN_URL`, `TURN_USERNAME`, and `TURN_CREDENTIAL` before deployment. The worker alone receives the relay secret. The settings panel shows the transport in use. The WebSocket fallback can use more bandwidth, especially on browsers without H.264 WebCodecs.

## Checks and limitations

Run from the project root with Python 3.12 and Node 24. Tests use synthetic audio, an in-process web app, simulated devices and mocked model and transport responses.

    uv run --python 3.12 --with numpy --with starlette --with websockets python -m unittest discover -s tests -v
    npm install --no-save --ignore-scripts jsdom@30.0.1
    node tests/client.cjs

The end-to-end test makes a real call against a deployment. It joins through the private link in Chromium, with a PipeWire virtual microphone that asks a synthesized question and a virtual speaker that is recorded together with the avatar. It reports frame rate, dropped frames, the per-frame offset between picture and heard audio, blinks and head motion. Then GPT-6.3 Astra watches the recording with sound through the Codex CLI and scores lip sync and naturalness:

    uv run --python 3.12 --with playwright --with websockets --with av --with numpy \
        --with opencv-python-headless --with mediapipe==0.10.32 python tests/e2e/call.py "<call link>" NAME
    tests/e2e/judge.sh artifacts/e2e/NAME

`tests/e2e/conversation.py` holds a real back-and-forth call instead: a synthetic caller follows the script in `tests/e2e/script.py` (a weekend trip from Munich, with interruptions) while Lena answers live. It renders `artifacts/e2e/NAME/linkedin.mp4`, a 1080×1350 H.264 video with Lena, captions, a waveform for each voice, a turn timeline and the delays measured from the caller's last word (also saved to `latency.json`). It needs the same arguments as `call.py` plus `--with pillow`. It also writes `call.mp4` (Lena's video and voice only) and `context.md`, so `tests/e2e/judge.sh artifacts/e2e/NAME` can review the call. Once the call is judged, `compose NAME` re-renders it with a closing card that shows the review loop and the verdict. `tests/e2e/dialogue.py NAME` rehearses the same script audio-only against the voice session, without the avatar, and writes `artifacts/dialogue/NAME/lena-rehearsal.m4a`.

The default launch also runs a GPU check before deploying. It loads the renderer, renders previews, checks camera inference, feeds AVTR‑1's bundled example speech followed by silence, and decodes the resulting H.264 stream. The Realtime voice is a remote service, so the GPU check does not exercise it. Watch the build logs for frame count, elapsed time and peak PyTorch allocation. This serial check does not measure live network latency. Confirm the full connection with a real call.

The image installs AVTR‑1's pinned source revision with PyTorch 2.7.1 and CUDA 12.8, plus a newer libstdc++ that its prebuilt TensorRT plugins require. The Modal tunnel API is experimental.

## Sources and terms

The launcher retrieves [AVTR‑1](https://github.com/avaturn-live/avtr-1/tree/eb1e5a89ed7bec3debe712b090efd676b3a420bd) during the image build. The voice setup follows AVTR‑1's own streaming demo, which uses the OpenAI Realtime API. This repository contains integration code only. The stock choices come from [reference_frames](https://huggingface.co/avaturn-live/avtr-1/tree/main/avatars_artifacts/reference_frames). The renderer extracts facial features and motion from those images. To add your own avatar, put a 16:9 PNG named `{id}.png` in `portraits/` and add `{id}` with a voice to `AVATARS` in `realtime/catalog.py`. If the mouth barely moves in the end-to-end test, set a `LIP_GAIN` for it. Then run the full launch so it renders the preview. The loader stretches every portrait to 1280×720. A good portrait faces the camera with a closed, relaxed mouth, even light and the head and shoulders centered. Lena was generated with the Codex CLI from `Strahlendes Porträt einer blonden Frau.png`. Use portraits of real people only with their consent.

This setup is intended for noncommercial evaluation. Review the [upstream component licenses](https://github.com/avaturn-live/avtr-1/blob/eb1e5a89ed7bec3debe712b090efd676b3a420bd/LICENSE.md), [renderer license](https://github.com/avaturn-live/avtr-1/blob/eb1e5a89ed7bec3debe712b090efd676b3a420bd/LICENSE-RENDERER.md), [third-party notices](https://github.com/avaturn-live/avtr-1/blob/eb1e5a89ed7bec3debe712b090efd676b3a420bd/THIRD-PARTY-NOTICES.md), the [Azure OpenAI terms](https://learn.microsoft.com/legal/cognitive-services/openai/), and [Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) before use. The bundled InsightFace models have separate noncommercial research restrictions.

## License

The code in this repository is released under the [MIT License](LICENSE). AVTR‑1's weights and renderer, the InsightFace models it bundles, and the other upstream components keep their own licenses, listed under [Sources and terms](#sources-and-terms).
