"use strict";
const $ = (id) => document.getElementById(id);
const main = document.querySelector("main"),
  clock = document.querySelector("time");
let key = new URLSearchParams(location.hash.slice(1)).get("key");
try {
  if (key) {
    sessionStorage.setItem("avtr-key", key);
    history.replaceState(null, "", location.pathname);
  } else key = sessionStorage.getItem("avtr-key");
} catch {
  /* Users can open the private link with session storage disabled. */
}

let catalog, avatar, session, camera, testing, portraitURL;
let muted = false,
  quiet = false,
  captions = false,
  changingCamera = false;
let toastTimer, captionTimer;
const displayName = (id) => id[0].toUpperCase() + id.slice(1);
const stopTracks = (stream) => stream?.getTracks().forEach((t) => t.stop());
const send = (ws, data) => ws.send(JSON.stringify(data));
const icon = (id, name) =>
  $(id)
    .querySelector("use")
    .setAttribute("href", "#i-" + name);
function label(id, value, pressed) {
  $(id).title = value;
  $(id).setAttribute("aria-label", value);
  if (pressed !== undefined) $(id).setAttribute("aria-pressed", pressed);
}
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 6000);
}
function status(text, state) {
  $("status").textContent = text;
  main.dataset.state = state;
}
function caption(word) {
  if (!captions || !session) return;
  const line = $("caption");
  line.textContent = (line.textContent + word).slice(-112).trimStart();
  line.hidden = !line.textContent;
  clearTimeout(captionTimer);
  captionTimer = setTimeout(clearCaption, 3200);
}
function clearCaption() {
  $("caption").hidden = true;
  $("caption").textContent = "";
}
function updateUI() {
  const active = Boolean(session);
  $("call").disabled = !catalog;
  $("call").classList.toggle("end", active);
  $("call").querySelector("span").textContent = !catalog
    ? "Device test"
    : !active
      ? "Start call"
      : session.ready
        ? "End call"
        : "Cancel";
  $("choose").disabled = active;
  $("voice").disabled = active || !catalog;
  $("input").disabled = active || Boolean(testing);
  $("lens").disabled = Boolean(camera);
  $("test").hidden = active;
  $("transport").textContent = session?.mode ? "Connected via " + session.mode : "";
  $("observed").textContent = camera && active && session.ready ? "Analyzing…" : "You";
  clock.hidden = !session?.ready;
}
for (const el of document.querySelectorAll("dialog")) {
  const x = document.createElement("button");
  x.innerHTML = '<svg><use href="#i-close"/></svg>';
  x.setAttribute("aria-label", "Close");
  el.querySelector(".heading").append(x);
  x.onclick = () => el.close();
  el.querySelector(".done")?.addEventListener("click", () => el.close());
  el.addEventListener("click", (e) => {
    if (e.target !== el) return;
    const r = el.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      el.close();
  });
}
$("help").onclick = () => $("info").showModal();
$("link").onclick = () => $("access").showModal();
$("access").querySelector("form").onsubmit = (event) => {
  event.preventDefault();
  const address = $("address");
  const url = new URL(address.value);
  if (
    url.protocol !== "https:" ||
    !url.hostname.endsWith(".modal.run") ||
    !url.hash.startsWith("#key=")
  ) {
    address.setCustomValidity("Use the full HTTPS link printed by the launcher.");
    address.reportValidity();
    return;
  }
  location.assign(url.href);
  if (url.origin === location.origin) location.reload();
};
$("address").oninput = () => $("address").setCustomValidity("");
function refreshFull() {
  const full = document.fullscreenElement || main.classList.contains("expanded");
  label("fullscreen", full ? "Exit full screen" : "Enter full screen");
  icon("fullscreen", full ? "small" : "full");
}
$("fullscreen").onclick = async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (main.requestFullscreen && !main.classList.contains("expanded")) {
    try {
      await main.requestFullscreen();
    } catch {
      main.classList.add("expanded");
    }
  } else main.classList.toggle("expanded");
  refreshFull();
};
document.addEventListener("fullscreenchange", refreshFull);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    main.classList.remove("expanded");
    refreshFull();
  }
});

async function authenticated(path) {
  const response = await fetch(path, {
    headers: { Authorization: "Bearer " + key },
    cache: "no-store",
  });
  if (!response.ok) throw Error("Call link or avatar unavailable.");
  return response;
}
let warmed = 0;
function warm() {
  // Start the GPU worker while the page is in use so Start call skips the model load.
  if (!catalog || session || document.hidden || Date.now() - warmed < 60000) return;
  warmed = Date.now();
  fetch("/api/warm", { method: "POST", headers: { Authorization: "Bearer " + key } }).catch(
    () => (warmed = 0), // Best effort: a failed warm-up only means a slower first call.
  );
}
document.addEventListener("visibilitychange", warm);
async function portrait(id, small = false) {
  const r = await authenticated("/api/preview/" + id + (small ? "-small" : ""));
  if (!r.headers.get("content-type")?.startsWith("image/jpeg")) throw Error("No preview");
  return URL.createObjectURL(await r.blob());
}
let choosing = false;
async function selectAvatar(id) {
  if (session || choosing) return;
  choosing = true;
  try {
    const url = await portrait(id);
    if (portraitURL) URL.revokeObjectURL(portraitURL);
    $("portrait").src = portraitURL = url;
    $("portrait").hidden = $("identity").hidden = false;
    $("name").textContent = displayName(id);
    avatar = id;
    $("voice").value = catalog.avatars[id];
    for (const button of $("grid").children)
      button.setAttribute("aria-pressed", button.dataset.id === id);
    $("picker").close();
    status("Ready", "ready");
    warm();
  } finally {
    choosing = false;
  }
}
$("choose").onclick = () => {
  if (!$("grid").childElementCount) {
    for (const id of Object.keys(catalog.avatars)) {
      const button = document.createElement("button");
      button.dataset.id = id;
      button.setAttribute("aria-pressed", id === avatar);
      const img = document.createElement("img");
      img.alt = "";
      const name = document.createElement("span");
      name.textContent = displayName(id);
      button.append(img, name);
      $("grid").append(button);
      portrait(id, true)
        .then((url) => (img.src = url))
        .catch(() => (img.hidden = true));
      button.onclick = () =>
        selectAvatar(id).catch(() => {
          $("picker").close();
          toast("Avatar unavailable.");
        });
    }
  }
  $("picker").showModal();
};
async function init() {
  if (key && location.protocol !== "file:") {
    try {
      catalog = await (await authenticated("/api/catalog")).json();
      $("voice").replaceChildren(
        ...catalog.voices.map((id) => new Option(id[0].toUpperCase() + id.slice(1), id)),
      );
      await selectAvatar(catalog.default);
    } catch {
      catalog = null;
      toast("Check the private link and the deployment, then try again.");
    }
  }
  if (!catalog) {
    $("welcome").hidden = false;
    status("Preview", "preview");
  }
  updateUI();
  $("call").disabled = false;
  if (!catalog) icon("call", "gear");
}

const audioOptions = () => ({
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: 1,
  ...($("input").value ? { deviceId: { exact: $("input").value } } : {}),
});
async function devices() {
  try {
    const available = await navigator.mediaDevices.enumerateDevices();
    for (const [id, type] of [
      ["lens", "videoinput"],
      ["input", "audioinput"],
    ]) {
      const select = $(id),
        previous = select.value;
      select.length = 1;
      for (const d of available) {
        if (d.kind === type && d.label && d.deviceId !== "default")
          select.add(new Option(d.label, d.deviceId));
      }
      select.value = previous;
      if (select.selectedIndex === -1) select.selectedIndex = 0;
    }
  } catch {
    /* Device names become available once permission is granted. */
  }
}
$("settings").onclick = () => {
  devices();
  $("preferences").showModal();
};
function stopTest() {
  if (!testing) return;
  cancelAnimationFrame(testing.animation);
  stopTracks(testing.stream);
  testing.context.close();
  testing = null;
  $("test").textContent = "Test microphone";
  $("level").hidden = true;
  $("input").disabled = Boolean(session);
}
$("preferences").onclose = stopTest;
$("test").onclick = async () => {
  if (testing) return stopTest();
  const device = (testing = { context: new AudioContext() });
  try {
    device.context.resume();
    const stream = await navigator.mediaDevices.getUserMedia({ audio: audioOptions() });
    if (testing !== device) return stopTracks(stream);
    device.stream = stream;
    devices();
    const meter = device.context.createAnalyser();
    device.context.createMediaStreamSource(stream).connect(meter);
    const data = new Float32Array(meter.fftSize);
    $("level").hidden = false;
    $("test").textContent = "Stop test";
    $("input").disabled = true;
    function frame() {
      meter.getFloatTimeDomainData(data);
      $("level").value = Math.min(1, Math.sqrt(data.reduce((s, n) => s + n * n, 0) / data.length) * 7);
      device.animation = requestAnimationFrame(frame);
    }
    frame();
  } catch {
    if (testing === device) {
      stopTest();
      $("test").textContent = "Microphone unavailable · Retry";
    }
  }
};
$("mic").onclick = () => {
  muted = !muted;
  if (session?.mic) session.mic.enabled = !muted;
  label("mic", muted ? "Unmute microphone" : "Mute microphone", muted);
  icon("mic", muted ? "mic-off" : "mic");
};
$("volume").onclick = () => {
  quiet = !quiet;
  if (session?.gain) session.gain.gain.value = +!quiet;
  label("volume", quiet ? "Unmute speaker" : "Mute speaker", quiet);
  icon("volume", quiet ? "volume-off" : "volume");
};
$("cc").onclick = () => {
  captions = !captions;
  label("cc", captions ? "Hide avatar captions" : "Show avatar captions", captions);
  if (!captions) clearCaption();
  else if (!session) toast("Avatar captions will appear during the call.");
};
function shareCamera() {
  $("self").hidden = !camera;
  $("lens").disabled = Boolean(camera);
  $("local").srcObject = camera || null;
  $("observed").textContent = camera && session?.ready ? "Analyzing…" : "You";
  label("camera", camera ? "Turn off camera" : "Turn on camera", Boolean(camera));
  icon("camera", camera ? "camera" : "camera-off");
  if (session?.ready) {
    send(session.ws, { type: "camera", on: Boolean(camera) });
    session.sender
      ?.replaceTrack(camera?.getVideoTracks()[0] || null)
      .catch(() => toast("Camera stream failed."));
  }
}
function stopCamera() {
  stopTracks(camera);
  camera = null;
  shareCamera();
}
$("camera").onclick = async () => {
  if (changingCamera) return;
  if (camera) return stopCamera();
  const current = session;
  changingCamera = true;
  try {
    const lens = $("lens").value;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 480 },
        height: { ideal: 320 },
        frameRate: { ideal: 8, max: 12 },
        ...(lens ? { deviceId: { exact: lens } } : { facingMode: "user" }),
      },
    });
    if (current !== session) return stopTracks(stream);
    camera = stream;
    stream.getVideoTracks()[0].onended = stopCamera;
    shareCamera();
    toast(
      session?.ready
        ? "Camera analysis is on."
        : "During the call, the avatar will see you through your camera.",
    );
  } catch {
    toast("Camera unavailable. Check your browser permissions.");
  } finally {
    changingCamera = false;
  }
};
$("hide").onclick = stopCamera;

function end(s, reason) {
  if (!s || session !== s) return;
  session = null;
  clearTimeout(s.coldStart);
  clearTimeout(s.timeout);
  clearInterval(s.timer);
  clearInterval(s.snapshots);
  stopTracks(s.stream);
  s.worklet?.disconnect();
  s.player?.close();
  s.pc?.close();
  s.control?.close();
  s.ws?.close();
  s.context.close();
  $("remote").srcObject = null;
  $("remote").hidden = $("screen").hidden = true;
  stopCamera();
  clearCaption();
  updateUI();
  status("Ready", "ready");
  if (reason) toast(reason);
}
function snapshot(s) {
  const canvas = document.createElement("canvas");
  canvas.width = 320;
  canvas.height = 216;
  s.snapshots = setInterval(() => {
    const current = camera;
    if (!camera || $("local").readyState < 2 || s.ws.bufferedAmount > 64000) return;
    canvas.getContext("2d").drawImage($("local"), 0, 0, 320, 216);
    canvas.toBlob(
      (blob) => {
        if (current === camera && session === s && blob && s.ws.readyState === 1)
          s.ws.send(new Blob(["c", blob]));
      },
      "image/jpeg",
      0.72,
    );
  }, 300);
}
async function fallback(s) {
  s.pc?.close();
  s.sender = s.pc = null;
  $("remote").srcObject = null;
  if (session !== s) return;
  const player = (s.player = new Player(s.context, s.gain, $("screen"), caption, (message) =>
    end(s, message),
  ));
  const h264 = await player.prepare();
  await s.context.audioWorklet.addModule("mic.js");
  if (session !== s) return;
  send(s.ws, { type: "socket", h264 });
}
function waitFor(pc, event, check, ms) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => finish(false), ms);
    function finish(ok) {
      pc.removeEventListener(event, test);
      clearTimeout(timer);
      resolve(ok);
    }
    function test() {
      if (check()) finish(true);
      else if (["failed", "closed"].includes(pc.connectionState)) finish(false);
    }
    pc.addEventListener(event, test);
    test();
  });
}
async function offer(s) {
  clearTimeout(s.coldStart);
  status("Connecting", "connecting");
  try {
    const pc = (s.pc = new RTCPeerConnection({
      iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
    }));
    pc.addTrack(s.mic, s.stream);
    s.sender = pc.addTransceiver("video", { direction: "sendrecv" }).sender;
    const received = new MediaStream();
    $("remote").srcObject = received;
    pc.ontrack = (event) => {
      if (s.pc !== pc || session !== s) return;
      received.addTrack(event.track);
      if (event.track.kind === "audio")
        s.context.createMediaStreamSource(new MediaStream([event.track])).connect(s.gain);
    };
    await pc.setLocalDescription(await pc.createOffer());
    await waitFor(pc, "icegatheringstatechange", () => pc.iceGatheringState === "complete", 2100);
    if (session === s) send(s.ws, { type: "offer", sdp: pc.localDescription.sdp });
  } catch {
    await fallback(s);
  }
}
async function answer(s, sdp) {
  const pc = s.pc;
  try {
    await pc.setRemoteDescription({ type: "answer", sdp });
    const ok = await waitFor(
      pc,
      "connectionstatechange",
      () => pc.connectionState === "connected",
      5500,
    );
    if (ok && session === s) {
      send(s.ws, { type: "rtc" });
      pc.onconnectionstatechange = () => {
        if (pc.connectionState === "failed")
          end(s, "WebRTC disconnected. Start a new call to reconnect.");
      };
      return;
    }
  } catch {
    /* Try TLS below. */
  }
  await fallback(s);
}
function ready(s, mode) {
  s.ready = true;
  s.mode = mode;
  if (s.player) {
    const mic = s.context.createMediaStreamSource(s.stream);
    s.worklet = new AudioWorkletNode(s.context, "avtr-microphone");
    s.worklet.port.onmessage = ({ data }) => {
      if (session !== s || s.ws.readyState !== 1) return;
      if (s.ws.bufferedAmount > 256000) return end(s, "Upload stalled. Check your connection.");
      s.ws.send(new Blob(["m", data]));
    };
    mic.connect(s.worklet).connect(s.context.destination);
    snapshot(s);
  } else {
    $("remote").onplaying = () => {
      if (session === s) $("remote").hidden = false;
    };
    $("remote")
      .play()
      .catch(() => toast("Tap the video to resume playback."));
  }
  clearTimeout(s.coldStart);
  clearTimeout(s.timeout);
  status("Live", "live");
  const started = Date.now();
  function elapsed() {
    const t = Math.floor((Date.now() - started) / 1000);
    clock.textContent = [Math.floor(t / 60), t % 60].map((n) => String(n).padStart(2, "0")).join(":");
  }
  elapsed();
  s.timer = setInterval(elapsed, 1000);
  updateUI();
  shareCamera();
}
function media(s, url, ticket) {
  const ws = (s.ws = new WebSocket(url));
  ws.binaryType = "arraybuffer";
  ws.onopen = () => ws.send(ticket);
  ws.onmessage = async ({ data }) => {
    if (session !== s) return;
    try {
      if (typeof data !== "string") return s.player.receive(data);
      const event = JSON.parse(data);
      if (event.type === "negotiate") await offer(s);
      if (event.type === "answer") await answer(s, event.sdp);
      if (event.type === "fallback") await fallback(s);
      if (event.type === "ready") ready(s, event.mode);
      if (event.type === "caption") caption(event.text);
      if (event.type === "vision" && camera) $("observed").textContent = event.text;
    } catch {
      end(s, "Could not start media playback. Use an up-to-date browser and retry.");
    }
  };
  ws.onclose = (e) =>
    end(s, e.code === 4008 ? "Call timed out." : "Call disconnected. Start a new call to retry.");
}
async function start() {
  if (!navigator.mediaDevices || !window.AudioContext)
    return toast("Use HTTPS in a browser with microphone support.");
  const s = (session = { context: new AudioContext() });
  status("Microphone access", "connecting");
  updateUI();
  try {
    await s.context.resume();
    s.gain = s.context.createGain();
    s.gain.gain.value = +!quiet;
    s.gain.connect(s.context.destination);
    const stream = await navigator.mediaDevices.getUserMedia({ audio: audioOptions() });
    if (session !== s) return stopTracks(stream);
    s.stream = stream;
    s.mic = stream.getAudioTracks()[0];
    s.mic.enabled = !muted;
    s.mic.onended = () => end(s, "Microphone disconnected.");
    status("Starting avatar", "connecting");
    if (camera) toast("Camera on. The avatar will see you.");
    s.coldStart = setTimeout(() => {
      if (session === s && !s.ws) status("Loading models…", "connecting");
    }, 8500);
    s.timeout = setTimeout(() => end(s, "The avatar took too long to start. Try again."), 255000);
    const ws = (s.control = new WebSocket(
      (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/session",
    ));
    ws.onopen = () => send(ws, { key, avatar, voice: $("voice").value });
    ws.onmessage = ({ data }) => {
      if (session !== s) return;
      const { url, ticket } = JSON.parse(data);
      media(s, url, ticket);
    };
    ws.onclose = (e) => {
      if (!s.ws)
        end(
          s,
          e.code === 4003
            ? "Reopen your private call link."
            : "Avatar unavailable or busy. Please retry.",
        );
    };
  } catch {
    end(s, "Allow microphone access and check the selected input.");
  }
}
$("call").onclick = () => {
  if (!catalog) return $("settings").click();
  if (session) end(session);
  else start();
};
$("remote").onclick = () => {
  session?.context.resume();
  $("remote")
    .play()
    .catch(() => {});
};
window.addEventListener("pagehide", () => {
  end(session);
  stopCamera();
  stopTest();
});
init();
