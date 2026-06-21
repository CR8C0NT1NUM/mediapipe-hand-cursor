// hand-cursor.js — a webcam hand → on-screen cursor, with the hard-won
// smoothing/latency/pinch machinery that makes it actually feel good.
//
// Usage:
//   import { HandCursor } from './hand-cursor.js';
//   const hc = new HandCursor({
//     onCursor: ({ x, y, pinching, justPinched, justReleased }) => { ... },
//     onStatus: (msg) => console.log(msg),
//   });
//   await hc.start();   // prompts for camera; call from a click handler
//
// x / y are in CSS pixels (top-left origin), already mirrored so moving your
// hand right moves the cursor right. `pinching` is debounced with hysteresis;
// `justPinched` / `justReleased` fire once on the transition (use them for
// click / drag-start / drag-end).
//
// What's doing the heavy lifting (none of it is obvious; all of it was tuned):
//   • the worker races GPU vs CPU and keeps the faster delegate (see hand-worker.js)
//   • a One Euro filter smooths jitter without adding lag during fast moves
//   • pinch uses size-normalised thumb↔index distance + hysteresis (no flicker)
//   • frames are capture-timestamped so we interpolate/predict through latency
//   • a teleport gate rejects single-frame jumps (phantom detections)

const WRIST = 0, THUMB_TIP = 4, INDEX_TIP = 8, MIDDLE_MCP = 9;

// Pinch hysteresis: close past 0.42 to engage, must open past 0.58 to release.
// The gap kills the flicker you get from a single threshold at the boundary.
const PINCH_START = 0.42, PINCH_END = 0.58;
// One Euro filter constants. min_cutoff sets smoothing at rest; beta lets the
// filter "open up" (less smoothing, less lag) as the hand moves faster.
const EURO_MIN_CUTOFF = 1.2, EURO_BETA = 7.0, EURO_D_CUTOFF = 1.0;
const TELEPORT_DIST = 0.35;          // normalised wrist jump that means "phantom"
const REACH_MX = 0.14, REACH_MY = 0.18; // dead margins → full-screen reach
const INFER_W = 320, INFER_H = 240;  // downscale before inference (speed)
const LAG_FACTOR = 0.1, MAX_EXTRAPOLATE = 2.4, EXTRA_MS = 70;
const SLOT_STALE_MS = 350, INTERP_GAP_MS = 400, PINCH_STALE_MS = 300;
const DELEGATE_KEY = 'handcursor.delegate.v1';
const CAMERA_KEY = 'handcursor.cameraId.v1';

const euroAlpha = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
const reach = (v, m) => Math.min(1, Math.max(0, (v - m) / (1 - 2 * m)));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
const dist2d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export class HandCursor {
  constructor(opts = {}) {
    this.onCursor = opts.onCursor || (() => {});
    this.onStatus = opts.onStatus || (() => {});
    this.workerUrl = opts.workerUrl || new URL('./hand-worker.js', import.meta.url).href;
    this.wasmBase = opts.wasmBase ||
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
    this.modelPath = opts.modelPath ||
      'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

    this.video = opts.video || Object.assign(document.createElement('video'),
      { autoplay: true, muted: true, playsInline: true });
    this.worker = null; this.delegate = null; this.running = false;
    this.inFlight = false; this.stream = null;
    this.slot = { t0: 0, lm0: null, t1: 0, lm1: null };
    this.out = null; this.dv = null;          // One Euro state (value + velocity)
    this.lastLoopT = 0; this.lastDetT = 0; this.interval = 100;
    this.pinching = false; this.lastSeen = 0;
  }

  // ---- worker: race delegates once, then trust the persisted winner ----
  async ensureWorker() {
    if (this.worker && this.delegate) return this.delegate;
    const code = await (await fetch(this.workerUrl)).text();
    const worker = new Worker(URL.createObjectURL(
      new Blob([code], { type: 'text/javascript' })), { type: 'module' });
    const stored = localStorage.getItem(DELEGATE_KEY);

    const ready = new Promise((resolve, reject) => {
      worker.onmessage = (e) => {
        if (e.data.type === 'ready') resolve(e.data);
        else if (e.data.type === 'error') reject(new Error(e.data.message));
      };
      worker.onerror = (e) => reject(new Error(e.message || 'worker failed'));
    });
    worker.postMessage({
      type: 'init', choice: stored || null,
      wasmBase: this.wasmBase, modelPath: this.modelPath,
    });
    const timeoutMs = stored ? 25000 : 45000; // first race is slow (two builds)
    const timeout = new Promise((_, r) =>
      setTimeout(() => r(new Error('hand engine init timed out')), timeoutMs));

    let msg;
    try { msg = await Promise.race([ready, timeout]); }
    catch (err) { worker.terminate(); throw err; }

    worker.onmessage = (e) => {
      if (e.data.type === 'landmarks') {
        this.onResult(e.data.landmarks, e.data.ts);
        this.inFlight = false;
      }
    };
    worker.onerror = () => { this.inFlight = false; };
    this.worker = worker;
    this.delegate = msg.delegate;
    localStorage.setItem(DELEGATE_KEY, msg.delegate);
    if (msg.bench && msg.bench.GPU !== undefined) {
      const f = (v) => (v > 0 ? `${v.toFixed(0)}ms` : 'n/a');
      this.onStatus(`raced: GPU ${f(msg.bench.GPU)} vs CPU ${f(msg.bench.CPU)} → ${msg.delegate} wins`);
    }
    return this.delegate;
  }

  // ---- camera: prefer a real built-in over iPhone Continuity ----
  async openCamera() {
    const pick = async () => {
      const cams = (await navigator.mediaDevices.enumerateDevices())
        .filter((d) => d.kind === 'videoinput');
      const stored = localStorage.getItem(CAMERA_KEY);
      if (stored && cams.some((c) => c.deviceId === stored)) return stored;
      const builtin = cams.find((c) => /facetime|built-in/i.test(c.label));
      if (builtin) return builtin.deviceId;
      const nonPhone = cams.find((c) => c.label && !/iphone|continuity|desk view/i.test(c.label));
      return (nonPhone || cams[0])?.deviceId;
    };
    const id = await pick();
    const v = { width: 640, height: 480, frameRate: { ideal: 30 } };
    if (id) v.deviceId = { exact: id };
    this.stream = await navigator.mediaDevices.getUserMedia({ video: v });
    if (id) localStorage.setItem(CAMERA_KEY, id);
    this.video.srcObject = this.stream;
    await this.video.play();
  }

  async start() {
    if (this.running) return;
    this.onStatus('waking hand tracking…');
    const delegate = await this.ensureWorker();
    await this.openCamera();
    this.running = true;
    this.onStatus(`hands on (${delegate})`);
    this.loop();
  }

  stop() {
    this.running = false;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
    this.slot = { t0: 0, lm0: null, t1: 0, lm1: null };
    this.out = null; this.dv = null; this.pinching = false; this.inFlight = false;
    this.onStatus('hands off');
  }

  async toggle() { return this.running ? this.stop() : this.start(); }

  staleMs() { return Math.max(SLOT_STALE_MS, this.interval * 2.5); }
  interpGapMs() { return Math.max(INTERP_GAP_MS, this.interval * 3); }

  // ---- one detection result lands: update slot + pinch state ----
  onResult(landmarks, ts) {
    const now = performance.now();
    const sampleT = ts || now;
    const lm = (landmarks || [])[0];
    const slot = this.slot;

    if (lm) {
      // Teleport gate: a >TELEPORT_DIST wrist jump within one fresh frame is a
      // phantom detection, not a real move — drop the interpolation anchor so we
      // snap rather than smear a cursor across the screen.
      if (slot.lm1 && sampleT - slot.t1 <= this.staleMs()
          && dist2d(lm[WRIST], slot.lm1[WRIST]) > TELEPORT_DIST) {
        slot.lm0 = null; slot.t0 = 0; this.out = null; this.dv = null;
      } else { slot.lm0 = slot.lm1; slot.t0 = slot.t1; }
      slot.lm1 = lm; slot.t1 = sampleT; this.lastSeen = now;

      // Pinch: thumb↔index distance, normalised by hand size (wrist↔middle-MCP)
      // so it's scale-invariant (works near and far from the camera).
      const size = dist(lm[WRIST], lm[MIDDLE_MCP]) || 1e-4;
      const ratio = dist(lm[THUMB_TIP], lm[INDEX_TIP]) / size;
      if (!this.pinching && ratio < PINCH_START) { this.pinching = true; this._pinchEdge = 'down'; }
      else if (this.pinching && ratio > PINCH_END) { this.pinching = false; this._pinchEdge = 'up'; }
    } else if (this.pinching && now - slot.t1 > PINCH_STALE_MS) {
      this.pinching = false; this._pinchEdge = 'up'; // hand vanished mid-pinch
    }

    // Adaptive cadence estimate (drives the stale/interp windows above).
    if (this.lastDetT) this.interval = this.interval * 0.8 + (sampleT - this.lastDetT) * 0.2;
    this.lastDetT = sampleT;
  }

  // ---- render-frame: interpolate to "now", One Euro smooth, emit cursor ----
  loop() {
    if (!this.running) return;
    this.maybeSendFrame();
    const now = performance.now();
    const dt = clamp((now - this.lastLoopT) / 1000, 0.001, 0.1);
    this.lastLoopT = now;

    const target = this.evalSlot(now);
    if (target) {
      if (!this.out) {
        this.out = target.map((p) => ({ x: p.x, y: p.y, z: p.z || 0 }));
        this.dv = target.map(() => ({ x: 0, y: 0, z: 0 }));
      } else {
        const ad = euroAlpha(EURO_D_CUTOFF, dt);
        for (let j = 0; j < target.length; j++) {
          const o = this.out[j], d = this.dv[j], t = target[j];
          for (const k of ['x', 'y', 'z']) {
            const raw = k === 'z' ? (t.z || 0) : t[k];
            d[k] += ((raw - o[k]) / dt - d[k]) * ad;            // velocity estimate
            const cutoff = EURO_MIN_CUTOFF + EURO_BETA * Math.abs(d[k]); // speed-adaptive
            o[k] += (raw - o[k]) * euroAlpha(cutoff, dt);       // smoothed position
          }
        }
      }
      const tip = this.out[INDEX_TIP];
      const x = (1 - reach(tip.x, REACH_MX)) * window.innerWidth;  // mirror X
      const y = reach(tip.y, REACH_MY) * window.innerHeight;
      const justPinched = this._pinchEdge === 'down';
      const justReleased = this._pinchEdge === 'up';
      this._pinchEdge = null;
      this.onCursor({ x, y, pinching: this.pinching, justPinched, justReleased });
    } else if (this.out) {
      this.out = null; this.dv = null;
      this.onCursor({ x: null, y: null, pinching: false, justPinched: false, justReleased: false });
    }
    requestAnimationFrame(() => this.loop());
  }

  // Interpolate the slot to `now`: blend the last two samples, allowing a small
  // forward extrapolation (MAX_EXTRAPOLATE) to hide inference latency.
  evalSlot(now) {
    const s = this.slot;
    if (!s.lm1 || now - s.t1 > this.staleMs()) return null;
    const span = s.t1 - s.t0;
    if (!s.lm0 || span <= 0 || span > this.interpGapMs()) return s.lm1;
    const maxA = Math.min(MAX_EXTRAPOLATE, 1 + EXTRA_MS / span);
    const a = clamp((now - this.interval * LAG_FACTOR - s.t0) / span, 0, maxA);
    return s.lm1.map((p1, j) => {
      const p0 = s.lm0[j];
      return {
        x: p0.x + (p1.x - p0.x) * a,
        y: p0.y + (p1.y - p0.y) * a,
        z: (p0.z || 0) + ((p1.z || 0) - (p0.z || 0)) * a,
      };
    });
  }

  // Send at most one frame at a time (backpressure): never queue inference.
  maybeSendFrame() {
    if (this.inFlight || this.video.readyState < 2 || !this.worker) return;
    this.inFlight = true;
    createImageBitmap(this.video, { resizeWidth: INFER_W, resizeHeight: INFER_H })
      .then((bitmap) => {
        if (this.worker) this.worker.postMessage(
          { type: 'frame', bitmap, ts: performance.now() }, [bitmap]);
        else { bitmap.close(); this.inFlight = false; }
      })
      .catch(() => { this.inFlight = false; });
  }
}
