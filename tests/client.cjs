const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { JSDOM } = require("jsdom");
const source = (name) => fs.readFileSync("web/" + name, "utf8");
const flush = () => new Promise((resolve) => setImmediate(resolve));

test("microphone worklet produces exact 80ms blocks at common sample rates", () => {
  for (const sampleRate of [24000, 44100, 48000, 96000]) {
    const sent = [];
    let processor;
    vm.runInNewContext(source("mic.js"), {
      sampleRate,
      AudioWorkletProcessor: class {
        port = { postMessage: (b) => sent.push(b) };
      },
      registerProcessor: (name, C) => {
        processor = new C();
      },
    });
    let count = sampleRate * 2;
    while (count > 0) {
      processor.process([[new Float32Array(Math.min(128, count)).fill(0.5)]]);
      count -= 128;
    }
    assert.equal(sent.length, 25);
    for (const block of sent) {
      assert.equal(block.byteLength, 3840);
      assert.equal(new Int16Array(block)[28], 16384);
    }
  }
});

test("video and captions follow audio playback time", async () => {
  const starts = [],
    displays = [];
  let Player;
  const globals = {
    Blob,
    TextDecoder,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    createImageBitmap: async () => ({ close() {} }),
    register: (p) => (Player = p),
  };
  vm.runInNewContext(source("player.js") + "\nregister(Player);", globals);
  const audio = {
    currentTime: 0,
    createBuffer: () => ({ getChannelData: () => new Float32Array(960) }),
    createBufferSource: () => ({
      connect() {},
      start(t) {
        starts.push(t);
      },
    }),
  };
  const canvas = { getContext: () => ({ drawImage: () => displays.push("image") }) };
  const player = new Player(audio, null, canvas, (text) => displays.push(text), assert.fail);
  for (let i = 0; i < 5; i++) {
    const frame = Buffer.alloc(1931);
    frame.writeUInt32LE(i);
    frame[4] = 2;
    frame.writeUInt16LE(1, 5);
    frame[7] = 65 + i;
    player.receive(frame.buffer.slice(frame.byteOffset, frame.byteOffset + frame.length));
  }
  await flush();
  player.draw();
  assert.equal(displays.length, 0);
  audio.currentTime = 0.2; // Frames start at 0.07 s, one every 40 ms
  player.draw();
  assert.deepEqual(displays, ["image", "A", "image", "B", "image", "C", "image", "D"]);
  assert.ok(Math.abs(starts.at(-1) - starts[0] - 0.16) < 1e-6);
  // With output latency (e.g. Bluetooth), a frame waits until its audio is heard.
  audio.outputLatency = 0.2;
  audio.currentTime = 0.3;
  player.draw();
  assert.equal(displays.length, 8);
  audio.currentTime = 0.44; // Frame E starts at 0.23 s; 0.44 - 0.2 is just past it
  player.draw();
  assert.deepEqual(displays.slice(8), ["image", "E"]);
  player.close();
});

test("a backlog is caught up by skipping silence, never by dropping video", async () => {
  const starts = [];
  let Player;
  vm.runInNewContext(source("player.js") + "\nregister(Player);", {
    Blob,
    TextDecoder,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    createImageBitmap: async () => ({ close() {} }),
    register: (p) => (Player = p),
  });
  const audio = {
    currentTime: 0,
    createBuffer: () => ({ getChannelData: () => new Float32Array(960) }),
    createBufferSource: () => ({ connect() {}, start: (t) => starts.push(t) }),
  };
  const player = new Player(audio, null, { getContext: () => ({}) }, () => {}, assert.fail);
  const frame = (i, loud) => {
    const f = Buffer.alloc(1930);
    f.writeUInt32LE(i);
    f[4] = 2;
    if (loud) f.writeInt16LE(8000, 7);
    return f.buffer.slice(f.byteOffset, f.byteOffset + f.length);
  };
  // Two seconds of silent frames arrive at once, as after a network stall.
  for (let i = 0; i < 50; i++) player.receive(frame(i, false));
  assert.ok(player.next - audio.currentTime <= 0.33, "silence beyond the target delay is skipped");
  assert.equal(player.frames.length, starts.length, "every scheduled sound keeps its frame");
  // Speech is never skipped, even while behind.
  for (let i = 50; i < 70; i++) player.receive(frame(i, true));
  assert.equal(starts.length, player.frames.length);
  assert.ok(player.next - audio.currentTime > 0.8);
  player.close();
});

async function client(authorized = true, rtc = false) {
  const page = new JSDOM(source("index.html"), {
    url: "https://site.test/" + (authorized ? "#key=test" : ""),
    runScripts: "outside-only",
    pretendToBeVisual: true,
  });
  const w = page.window;
  const $ = (id) => w.document.getElementById(id);
  const sockets = [],
    tracks = [],
    errors = [],
    requests = [];
  w.addEventListener("error", (event) => errors.push(event.message));
  w.HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  w.HTMLDialogElement.prototype.close = function () {
    this.open = false;
    this.onclose?.();
  };
  w.HTMLMediaElement.prototype.play = async function () {
    this.onplaying?.();
  };
  w.URL.createObjectURL = () => "blob:test";
  w.URL.revokeObjectURL = () => {};
  w.fetch = async (path, options) => {
    assert.equal(options.headers.Authorization, "Bearer test");
    requests.push((options.method ?? "GET") + " " + path);
    return {
      ok: true,
      headers: { get: () => "image/jpeg" },
      blob: async () => new Blob([]),
      json: async () => ({
        avatars: { maria: "marin", marcus: "cedar" },
        voices: ["marin", "cedar"],
        default: "maria",
      }),
    };
  };
  w.AudioContext = class {
    audioWorklet = { addModule: async () => {} };
    resume() {}
    close() {}
    createGain() {
      return { gain: {}, connect() {} };
    }
    createMediaStreamSource() {
      return { connect: (worklet) => worklet };
    }
  };
  w.AudioWorkletNode = class {
    port = {};
    connect() {}
    disconnect() {}
  };
  w.navigator.mediaDevices = {
    enumerateDevices: async () => [],
    getUserMedia: async () => {
      const track = {
        enabled: true,
        stop() {
          this.stopped = true;
        },
      };
      tracks.push(track);
      return { getTracks: () => [track], getAudioTracks: () => [track], getVideoTracks: () => [track] };
    },
  };
  w.WebSocket = class {
    sent = [];
    readyState = 1;
    constructor(url) {
      this.url = url;
      sockets.push(this);
    }
    send(s) {
      this.sent.push(s);
    }
    close() {
      this.readyState = 3;
    }
    event(e) {
      return this.onmessage({ data: JSON.stringify(e) });
    }
  };
  if (rtc) {
    w.MediaStream = class {
      addTrack() {}
    };
    w.RTCPeerConnection = class extends w.EventTarget {
      iceGatheringState = "complete";
      connectionState = "connected";
      localDescription = { sdp: "offer" };
      addTrack() {}
      addTransceiver() {
        return { sender: { replaceTrack: async () => {} } };
      }
      async createOffer() {}
      async setLocalDescription() {}
      async setRemoteDescription() {}
      close() {}
    };
  }
  w.eval(source("player.js") + "\n" + source("app.js"));
  await flush();
  return { w, $, sockets, tracks, errors, requests };
}

test("unauthenticated page offers a device check without GPU access", async () => {
  const { w, $, sockets, errors } = await client(false);
  try {
    assert.equal($("welcome").hidden, false);
    $("call").click();
    assert.equal($("preferences").open, true);
    assert.deepEqual(sockets, []);
    assert.deepEqual(errors, []);
  } finally {
    w.close();
  }
});

for (const rtc of [true, false])
  test("call lifecycle via " + (rtc ? "WebRTC" : "WebSocket"), async () => {
    const { w, $, sockets, tracks, errors, requests } = await client(true, rtc);
    try {
      assert.equal($("status").textContent, "Ready");
      assert.deepEqual(
        requests.filter((r) => r.startsWith("POST")),
        ["POST /api/warm"],
      );
      assert.equal($("name").textContent, "Maria");
      assert.equal(w.location.hash, "");
      $("choose").click();
      $("grid").lastChild.click();
      await flush();
      assert.equal($("name").textContent, "Marcus");
      assert.equal($("voice").value, "cedar");
      assert.equal($("voice").selectedOptions[0].text, "Cedar");
      $("cc").click();
      $("call").click();
      await flush();
      const [control] = sockets;
      control.onopen();
      assert.equal(JSON.parse(control.sent[0]).avatar, "marcus");
      await control.event({ url: "wss://test", ticket: "test-ticket" });
      const media = sockets[1];
      media.onopen();
      await media.event({ type: "negotiate" });
      if (rtc) await media.event({ type: "answer", sdp: "answer" });
      assert.equal(JSON.parse(media.sent.at(-1)).type, rtc ? "rtc" : "socket");
      await media.event({ type: "ready", mode: rtc ? "WebRTC" : "WebSocket" });
      assert.equal($("status").textContent, "Live");
      $("mic").click();
      assert.equal(tracks[0].enabled, false);
      $("mic").click();
      assert.equal(tracks[0].enabled, true);
      $("camera").click();
      await flush();
      assert.equal($("self").hidden, false);
      await media.event({ type: "vision", text: "Smiling" });
      assert.equal($("observed").textContent, "Smiling");
      await media.event({ type: "caption", text: " Hi" });
      assert.equal($("caption").textContent, "Hi");
      $("call").click();
      assert.equal(media.readyState, 3);
      assert.equal($("status").textContent, "Ready");
      assert.ok(tracks.every((t) => t.stopped));
      assert.deepEqual(errors, []);
    } finally {
      w.close();
    }
  });

test("cancelling while awaiting the worker releases devices", async () => {
  const { w, $, tracks, sockets } = await client();
  try {
    $("call").click();
    await flush();
    $("call").click();
    assert.equal(sockets[0].readyState, 3);
    assert.equal(tracks[0].stopped, true);
    assert.equal($("status").textContent, "Ready");
  } finally {
    w.close();
  }
});
