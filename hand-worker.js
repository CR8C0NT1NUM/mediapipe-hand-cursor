// MediaPipe HandLandmarker, run off the UI thread so slow inference can never
// freeze the page — and with the one trick that makes it usable on real
// hardware: DELEGATE RACING.
//
// On `init` we build BOTH a GPU and a CPU engine, time each on a few synthetic
// frames, and keep the faster one. This sounds redundant ("just use GPU") until
// you measure it: on an Intel Mac the GPU delegate initialised fine and ran at
// ~300ms/frame — 3fps, unusable — while CPU did ~30ms. "GPU initialised
// successfully" is NOT "GPU is fast". The only reliable signal is the clock.
//
// The winner is reported back so the page can persist it (localStorage) and skip
// the race on the next launch.
import { FilesetResolver, HandLandmarker } from
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

let landmarker = null;

function create(fileset, modelPath, delegate) {
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelPath, delegate },
    runningMode: 'VIDEO',
    numHands: 1,
    // 0.55 detection: phantom "hands" (faces, mugs) below this caused the cursor
    // to teleport across the screen. Presence/tracking stay lower so a real lock
    // is hard to lose once acquired.
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.4,
    minTrackingConfidence: 0.4,
  });
}

function benchCanvas() {
  const cv = new OffscreenCanvas(320, 240);
  const g = cv.getContext('2d');
  g.fillStyle = '#223';
  g.fillRect(0, 0, 320, 240);
  return cv;
}

function timeInstance(inst, cv, n = 3) {
  inst.detectForVideo(cv, performance.now()); // warmup: shader compile, alloc
  let total = 0;
  for (let i = 0; i < n; i++) {
    const t = performance.now();
    inst.detectForVideo(cv, performance.now());
    total += performance.now() - t;
  }
  return total / n;
}

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === 'init') {
    try {
      const fileset = await FilesetResolver.forVisionTasks(msg.wasmBase);
      const bench = {};

      if (msg.choice) {
        // A prior session already raced — honour the stored winner, with a
        // fallback to the other delegate if it suddenly fails to build.
        try {
          landmarker = await create(fileset, msg.modelPath, msg.choice);
        } catch (_) {
          const other = msg.choice === 'GPU' ? 'CPU' : 'GPU';
          landmarker = await create(fileset, msg.modelPath, other);
          msg.choice = other;
        }
        self.postMessage({ type: 'ready', delegate: msg.choice, bench });
        return;
      }

      // Race day: build both, time both, keep the winner.
      const candidates = {};
      const cv = benchCanvas();
      for (const d of ['GPU', 'CPU']) {
        try {
          const inst = await create(fileset, msg.modelPath, d);
          bench[d] = timeInstance(inst, cv);
          candidates[d] = inst;
        } catch (_) {
          bench[d] = -1; // delegate unavailable on this machine
        }
      }
      if (!candidates.GPU && !candidates.CPU) throw new Error('no delegate worked');

      const chosen = (candidates.GPU && candidates.CPU)
        ? (bench.GPU <= bench.CPU ? 'GPU' : 'CPU')
        : (candidates.GPU ? 'GPU' : 'CPU');
      landmarker = candidates[chosen];

      const loser = chosen === 'GPU' ? 'CPU' : 'GPU';
      if (candidates[loser]) { try { candidates[loser].close(); } catch (_) { /* best effort */ } }

      self.postMessage({ type: 'ready', delegate: chosen, bench });
    } catch (err) {
      self.postMessage({ type: 'error', message: err.message });
    }
    return;
  }

  if (msg.type === 'frame') {
    let landmarks = [];
    const t0 = performance.now();
    try {
      landmarks = landmarker ? (landmarker.detectForVideo(msg.bitmap, msg.ts).landmarks || []) : [];
    } catch (_) { /* drop a bad frame rather than die */ }
    msg.bitmap.close();
    // Echo the capture timestamp back: it lets the main thread know how old this
    // sample really is, so it can interpolate/predict the hand forward through
    // the inference latency instead of rendering a stale position.
    self.postMessage({
      type: 'landmarks', landmarks, inferMs: performance.now() - t0, ts: msg.ts,
    });
  }
};
