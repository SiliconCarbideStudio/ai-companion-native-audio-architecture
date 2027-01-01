/**
 * 纯同源静态 AudioWorklet 采集器（可直接放入网站静态目录，如 /worklets/pcm-capture-worklet.js）。
 *
 * 为什么不能用 Blob URL / 内联字符串注册 AudioWorklet？
 * - 生产站点开启严格 CSP（script-src 'self'）时，Blob URL 会被浏览器直接拦截静默失败！
 * - 必须作为独立静态 JS 文件随同源提供，同时配合主线程「1.25s 无帧自动回落 ScriptProcessorNode」兜底旧设备。
 *
 * 核心职责：
 * 1. 在独立音频渲染线程采集单声道 Float32 PCM，打包成小端 Int16 缓冲（默认 2048 采样/包）；
 * 2. 计算本帧绝对峰值 peak（主线程若持续收到 peak < 8 即可提示“麦克风被系统静音或占用”）；
 * 3. 通过 Transferable ArrayBuffer 零拷贝递交给主线程，直接经 WebSocket 二进制帧发给服务端；
 * 4. 服务端按握手时的 `audioCtx.sampleRate`（iPhone 常为 48000/44100Hz）执行因果抗混叠降采样至 16kHz。
 *
 * 主线程接入速查（关键 iOS Safari 保命顺序 + 物理三锁关麦）：
 *   1) 在用户点击按钮的【同步手势栈】里，先设 `navigator.audioSession.type = 'play-and-record'`
 *      （iOS 17+ 切成 'playback' 会把麦克风彻底锁死！）；
 *   2) 同步发起 `navigator.mediaDevices.getUserMedia({ audio: true, video: false })`
 *      （默认不强开 echoCancellation，避免 iOS 把外放降级为听筒哑巴音质）；
 *   3) 同步 `new AudioContext()` + 播一段 0.1s 静音 WAV 解锁唯一复用 `<audio>` 节点；
 *   4) 挂载本 worklet：`await ctx.audioWorklet.addModule('/worklets/pcm-capture-worklet.js')`；
 *   5) 【避坑一】绝不要在前端另写“停顿 1.x 秒自动发 commit”的定时器！断句全权交由服务端
 *      TurnTracker（2.0s 停顿 + 首尾静音精裁），否则会抢跑把开口前干等几十秒空气打包发出去；
 *   6) 【避坑二 · 物理三锁关麦】用户点「关麦」时，第一行必须同步执行：
 *        micTrack.enabled = false; userMuted = true; worklet.port.postMessage({ type: 'pause', paused: true });
 *      同时沿同一条 WebSocket 发 `{"type": "mute_state", "muted": true}`（不断连！），
 *      后端入口同步拒收非激活麦帧；再点「开麦」同步恢复 `micTrack.enabled = true` 即可秒级续采。
 */

class PcmCaptureWorkletProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    const requestedSize = Number(opts.chunkSize) || 2048;
    this._chunkSize = Math.max(256, Math.min(8192, requestedSize));
    this._buffer = new Int16Array(this._chunkSize);
    this._offset = 0;
    this._peak = 0;
    this._energySum = 0;
    this._stopped = false;
    this._paused = false;

    this.port.onmessage = (event) => {
      const msg = event && event.data;
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'pause') {
        this._paused = Boolean(msg.paused);
        if (this._paused) {
          this._offset = 0;
          this._peak = 0;
          this._energySum = 0;
        }
      } else if (msg.type === 'stop') {
        this._stopped = true;
      }
    };
  }

  process(inputs) {
    if (this._stopped) {
      return false;
    }
    const input = inputs && inputs[0];
    const channel = input && input[0];
    if (!channel || channel.length === 0 || this._paused) {
      return true;
    }

    for (let i = 0; i < channel.length; i += 1) {
      let sample = channel[i];
      if (sample > 1) sample = 1;
      else if (sample < -1) sample = -1;
      const int16 = sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff);
      this._buffer[this._offset] = int16;
      const absVal = int16 < 0 ? -int16 : int16;
      if (absVal > this._peak) this._peak = absVal;
      this._energySum += sample * sample;
      this._offset += 1;

      if (this._offset >= this._chunkSize) {
        const out = this._buffer;
        const rms = Math.sqrt(this._energySum / this._chunkSize);
        const peak = this._peak;
        this._buffer = new Int16Array(this._chunkSize);
        this._offset = 0;
        this._peak = 0;
        this._energySum = 0;
        // 零拷贝移交 ArrayBuffer 所有权给主线程
        this.port.postMessage(
          { type: 'pcm', pcm: out.buffer, peak, rms, sampleRate },
          [out.buffer],
        );
      }
    }
    return true;
  }
}

registerProcessor('pcm-capture-worklet', PcmCaptureWorkletProcessor);
