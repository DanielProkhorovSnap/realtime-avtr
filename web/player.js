"use strict";

// TLS fallback when ICE cannot establish a direct media path.
class Player {
  constructor(context, output, canvas, caption, fail) {
    this.context = context;
    this.output = output;
    this.canvas = canvas;
    this.caption = caption;
    this.fail = fail;
    this.frames = [];
    this.active = true;
    this.next = 0;
    this.sequence = 0;
    this.draw = this.draw.bind(this);
    this.raf = requestAnimationFrame(this.draw);
  }
  async prepare() {
    const config = {
      codec: "avc1.42C01F",
      codedWidth: 1280,
      codedHeight: 720,
      optimizeForLatency: true,
    };
    try {
      if (
        !window.VideoDecoder ||
        !(await VideoDecoder.isConfigSupported(config)).supported ||
        !this.active
      )
        return false;
      this.decoder = new VideoDecoder({
        output: (frame) => this.decoded(frame.timestamp, frame),
        error: () => {
          if (this.active) this.fail("Video decoding failed. Reconnect to retry.");
        },
      });
      this.decoder.configure(config);
      return true;
    } catch {
      this.decoder = null;
      return false;
    }
  }
  decoded(id, image) {
    const frame = this.frames.find((f) => f.id === id);
    if (!frame) image.close();
    else frame.image = image;
  }
  receive(data) {
    if (!this.active) return;
    const v = new DataView(data);
    const index = v.getUint32(0, true),
      type = v.getUint8(4),
      textSize = v.getUint16(5, true);
    const start = 7 + textSize;
    if (index !== this.sequence++ || start + 1920 >= data.byteLength)
      throw Error("Incomplete media packet");
    const text = new TextDecoder().decode(new Uint8Array(data, 7, textSize));
    const buffer = this.context.createBuffer(1, 960, 24000);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = v.getInt16(start + 2 * i, true) / 32768;
    const now = this.context.currentTime;
    if (this.next < now + 0.005) this.next = now + 0.07;
    if (this.next - now > 1.5) throw Error("Playback stalled");
    const id = index * 40000;
    // A network hiccup can deliver a backlog that would delay voice and face for the rest
    // of the call. Skip silent frames until the delay is back to normal: silence is
    // inaudible, and the video is still decoded to keep the decoder's reference frames.
    const skip = this.next - now > 0.25 && !text && samples.every((s) => Math.abs(s) < 0.01);
    if (!skip) {
      const source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.output);
      source.start(this.next);
      // Video is never dropped while its audio plays; this only trims a suspended tab.
      while (this.frames.length >= 48) this.frames.shift().image?.close();
      this.frames.push({ at: this.next, id, text });
      this.next += 0.04;
    }
    const bytes = new Uint8Array(data, start + 1920);
    if (type === 2) {
      if (skip) return;
      createImageBitmap(new Blob([bytes], { type: "image/jpeg" }))
        .then((image) => this.decoded(id, image))
        .catch(() => {});
    } else {
      this.decoder.decode(
        new EncodedVideoChunk({ type: type ? "key" : "delta", timestamp: id, data: bytes }),
      );
    }
  }
  draw() {
    // Show each frame when its audio is heard, not when it is scheduled: the output
    // latency is 20-50 ms on speakers and up to ~250 ms on Bluetooth headsets.
    // The worker already corrects AVTR-1's lip lead, for WebRTC and WebSocket alike.
    const latency = this.context.outputLatency || this.context.baseLatency || 0;
    const now = this.context.currentTime - latency;
    while (this.frames.length && this.frames[0].at <= now) {
      const first = this.frames[0];
      if (!first.image && now - first.at < 0.06) break;
      this.frames.shift();
      if (first.image) {
        this.canvas.getContext("2d").drawImage(first.image, 0, 0, 1280, 720);
        this.canvas.hidden = false;
        first.image.close();
      }
      if (first.text) this.caption(first.text);
    }
    this.raf = requestAnimationFrame(this.draw);
  }
  close() {
    this.active = false;
    cancelAnimationFrame(this.raf);
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    for (const frame of this.frames) frame.image?.close();
    this.frames = [];
  }
}
