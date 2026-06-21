# The GPU initialised perfectly. It ran at 3 frames per second.

*The war story behind this pattern. — Cameron Meese*

I was building a thing you control with your hands. No mouse, no keyboard — you point at the screen with your index finger and a cursor follows, you pinch your thumb and index together to click. MediaPipe's HandLandmarker does the actual computer-vision part, and it's genuinely good: feed it a video frame, get back 21 3D landmarks per hand. The hard part isn't the tracking. The hard part is everything around it.

This is the story of the bug that cost me an afternoon and taught me to never trust a success message again.

## The setup

MediaPipe lets you pick a *delegate* — the backend that runs the model. `GPU` or `CPU`. The docs, every tutorial, basic common sense: use the GPU. It's a vision model, GPUs eat vision models for breakfast. So I used the GPU.

```js
const landmarker = await HandLandmarker.createFromOptions(fileset, {
  baseOptions: { modelAssetPath: model, delegate: 'GPU' },
  runningMode: 'VIDEO',
  numHands: 1,
});
```

It initialised cleanly. No errors, no warnings, a perfectly happy `landmarker`. And the cursor was unusable. Not broken — *unusable*. It lurched across the screen a few times a second, like watching a webcam over dial-up. I assumed my smoothing code was wrong, or my render loop, or the camera. I rewrote the filter twice.

## The number that didn't lie

Eventually I stopped guessing and put a clock around the one thing I hadn't suspected — the inference call itself:

```js
const t = performance.now();
landmarker.detectForVideo(frame, performance.now());
console.log(performance.now() - t);
```

**~300 milliseconds.** Per frame. Three frames per second. On the GPU.

For comparison I swapped the single word `'GPU'` → `'CPU'` and measured again: **~30ms.** Ten times faster on the CPU. On this machine — an Intel Mac — the GPU delegate built successfully, reported no problem, and was an order of magnitude slower than just using the CPU. (Why? Some combination of an old integrated GPU, the WebGL→Metal translation layer, and shader paths that machine handles badly. It doesn't really matter why. What matters is that *nothing told me*.)

"GPU initialised successfully" had quietly become "GPU is catastrophically slow," and there was no signal anywhere that connected the two. The success message was true and useless.

## The fix: stop trusting, start timing

The lesson generalises past this one laptop: **you cannot know which delegate is faster on a machine you don't own.** A modern gaming PC will fly on GPU. A 2017 MacBook will crawl on it. A locked-down work laptop might not expose a GPU delegate at all. Hardcoding either choice is a bet you'll lose on somebody's machine.

So I stopped betting. On startup the worker builds **both** delegates, times each on a few throwaway frames, and keeps the winner:

```js
for (const d of ['GPU', 'CPU']) {
  try {
    const inst = await create(fileset, model, d);
    bench[d] = timeInstance(inst, cv);   // warmup + median of a few frames
    candidates[d] = inst;
  } catch (_) {
    bench[d] = -1;                        // delegate unavailable here
  }
}
const chosen = (bench.GPU > 0 && bench.GPU <= bench.CPU) ? 'GPU' : 'CPU';
```

A first launch pays for one extra build and a few warmup frames — a couple of seconds, once. The winner goes into `localStorage`, so every launch after that skips the race and starts on the right engine immediately. On my Intel Mac it picks CPU and the cursor snaps to life at 30fps. On a friend's gaming rig it picks GPU. Neither of us configured anything. That's the whole point — the machine votes with the clock, not with a success boolean.

## Everything else that had to be true

The delegate race got me from 3fps to 30. But 30fps of *raw landmarks* still feels bad, and that's the part nobody warns you about either. To make it feel like an actual cursor, four more things had to be right — all of them in this repo:

- **One Euro filter** for smoothing that's heavy when your hand is still (no jitter) and light when it's moving (no lag). A normal low-pass makes you pick one; this one adapts to speed.
- **Pinch hysteresis** — engage the pinch below one threshold, require opening past a *higher* one to release. A single threshold flickers maddeningly right at the boundary. And the distance is normalised by hand size, so pinch works the same whether your hand is near the camera or far.
- **Latency interpolation** — every frame carries the timestamp it was captured at, so the render loop can interpolate (and slightly predict) the hand's position *to the current instant* instead of drawing where your hand was 30ms ago.
- **A teleport gate** — if the detected wrist jumps impossibly far in one frame, that's a phantom (a face, a coffee mug, a poster). Snap rather than smear a 600px cursor streak across the screen.

None of that is in the MediaPipe tutorial. All of it is the difference between a demo and something you'd actually use.

## The takeaway

The bug wasn't in my code. It was in my assumption — that a thing reporting success was a thing working well. The most useful instrument I added that day was a `performance.now()` around the call I trusted most.

If you're shipping in-browser ML to machines you don't control: **race your backends and keep the fast one.** It's a dozen lines, it runs once, and it's the difference between your app working everywhere and your app working on your machine.

---

*The code is in this repo — `hand-worker.js` for the race, `hand-cursor.js` for the smoothing/pinch/latency machinery, `index.html` for a runnable demo.*
