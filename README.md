# mediapipe-hand-cursor

Turn a webcam into a usable on-screen cursor with MediaPipe HandLandmarker — point your index finger to move, pinch to click. ~400 lines, no build step, no framework.

The hand-tracking itself is the easy part (MediaPipe does it). The hard part — the part that took real tuning — is making it not feel awful: not freezing the page, not jittering, not lagging, not flickering on pinch, and not running at 3fps because the "GPU" delegate was secretly slow. That machinery is what this repo packages.

## Quick start

Camera access needs a secure context, so serve over `http://localhost` (not `file://`):

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

Click **Enable hand tracking**, allow the camera, point your finger, pinch to click. First launch races GPU vs CPU (a few seconds); the winner is cached.

MediaPipe wasm + the model load from a CDN by default — no install. Pass `wasmBase` / `modelPath` to `HandCursor` to self-host.

## Usage

```js
import { HandCursor } from './hand-cursor.js';

const hc = new HandCursor({
  onCursor: ({ x, y, pinching, justPinched, justReleased }) => {
    // x, y in CSS pixels (mirrored). pinching is debounced.
    // justPinched / justReleased fire once on the edge — use for click/drag.
  },
  onStatus: (msg) => console.log(msg),
});

await hc.start();   // call from a click handler (camera needs a user gesture)
// hc.stop(); hc.toggle();
```

## What's actually in here (and why)

| Piece | Why it matters |
|---|---|
| **Delegate racing** | On first init the worker builds **both** GPU and CPU engines, times them, and keeps the faster. "GPU initialised successfully" is not "GPU is fast" — on an Intel Mac the GPU ran at ~300ms/frame (3fps). The only honest signal is the clock. Winner persisted to `localStorage`. |
| **Off-thread worker** | Inference runs in a Web Worker, so a slow frame can never freeze the UI. One frame in flight at a time (backpressure) — never queue inference. |
| **One Euro filter** | Speed-adaptive smoothing: heavy smoothing at rest (no jitter), light smoothing on fast moves (no lag). A plain low-pass forces you to choose one or the other. |
| **Pinch hysteresis** | Engage below 0.42, release above 0.58 (thumb↔index distance, normalised by hand size so it's scale-invariant). The gap kills the flicker a single threshold gives at the boundary. |
| **Latency interpolation** | Frames are capture-timestamped; the render loop interpolates the last two samples to "now" with a small forward prediction, hiding inference latency instead of rendering stale positions. |
| **Teleport gate** | A single-frame wrist jump beyond a threshold is a phantom detection (a face, a mug) — snap instead of smearing the cursor across the screen. |

## Files

- `hand-cursor.js` — the reusable controller (worker mgmt, camera, smoothing, pinch, the cursor API).
- `hand-worker.js` — the Web Worker: MediaPipe + delegate racing.
- `index.html` — a tiny demo (finger → cursor, pinch → click buttons).
- `WRITEUP.md` — the war story behind the delegate-racing trick.

## Scope

Single hand, single cursor — deliberately. The production version this was extracted from adds a second hand, two-handed gestures (pinch-spread, twist), and DOM-magnetism; those are application-specific. Everything in the table above is general and lives here unchanged.

## License

MIT — see [LICENSE](LICENSE).
