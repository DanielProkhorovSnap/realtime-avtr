// Convert the hardware clock to the exact 24 kHz mono cadence the worker consumes.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sum = 0;
    this.count = 0;
    this.phase = 0;
    this.buffer = new Int16Array(1920);
    this.index = 0;
  }
  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (const sample of input) {
      this.phase += 24000;
      this.sum += sample;
      this.count++;
      if (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        this.buffer[this.index++] = Math.max(-32768, Math.min(32767, (this.sum * 32768) / this.count));
        this.count = this.sum = 0;
        if (this.index === 1920) {
          this.port.postMessage(this.buffer.buffer, [this.buffer.buffer]);
          this.buffer = new Int16Array(1920);
          this.index = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("avtr-microphone", Microphone);
