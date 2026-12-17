# Plan: Real-time webcam face detection in Next.js (ONNX, browser-only)

## Goal
A simple Next.js app in `React_APP_Face_Detact/`. It opens the laptop webcam and draws boxes around faces in real time. The fine-tuned YOLO26-nano model (`best.onnx`) runs in the browser with `onnxruntime-web`. No backend is needed.

## Code style (user requirement)
- Simplest implementation with the fewest lines. Target about 60–80 lines in `page.tsx`.
- Variable names must read like plain English, for example `videoElement`, `faceBoxesCanvas`, `modelInputSize`, `minimumFaceConfidence`, `scaleFromVideoToModel`, `detectedFaces`. No short names like `ctx`, `x1` or `s`.
- The user runs install and export commands by hand.

## What we know
- Model: `Model_Out/Train-2/waights/best.pt` is YOLO26-nano fine-tuned on WIDER FACE, with 1 class (`face`), trained at imgsz 1024.
- Last-epoch metrics: precision 0.84, recall 0.61, mAP50 0.71, mAP50-95 0.38. Recall is the weak spot, so some faces will be missed.
- Machine: Node v26, npm 12, Python 3.14 (too new for PyTorch), `uv` available. `ultralytics` is not installed.

## Status (as of 2026-12-16)
- [x] Plan agreed.
- [x] `best.onnx` exported by the user and copied to `Model_Out/Train-2/waights/best.onnx` (10 MB).
- [ ] **Step 1: scaffold the app. It FAILED in the Claude session because of an npm registry network timeout (`ETIMEDOUT` on registry.npmjs.org). Nothing was created. Run it by hand (see below).**
- [ ] Step 2: move `best.onnx` into the app.
- [ ] Step 3 and 4: write `page.tsx` and `globals.css`.
- [ ] Verify.

## Steps to resume

### 1. Scaffold the app (run by hand in a terminal)
```bash
cd "$HOME/Documents/GitHub/DEEP LEARNING/Face_Detection_model_using_fine_tuning"
npx create-next-app@latest React_APP_Face_Detact --ts --app --eslint --no-tailwind --no-src-dir --import-alias "@/*" --use-npm --yes
cd React_APP_Face_Detact && npm i onnxruntime-web
```
The quotes are needed because of the space in "DEEP LEARNING". If it times out again, check the internet or VPN, or run `npm ping`.

### 2. Put the model where the browser can load it
```bash
cd "$HOME/Documents/GitHub/DEEP LEARNING/Face_Detection_model_using_fine_tuning"
mkdir -p React_APP_Face_Detact/public/model
mv Model_Out/Train-2/waights/best.onnx React_APP_Face_Detact/public/model/best.onnx
```
The browser then loads it as `/model/best.onnx`. (Claude can do this step once the folder exists.)

If the ONNX file ever has to be re-exported (only if `best.onnx` is lost):
```bash
uv run --python 3.12 --with ultralytics --with onnx --with onnxslim \
  yolo export model=Model_Out/Train-2/waights/best.pt format=onnx imgsz=640
```
Export at 640, not 1024, because 1024 is much slower in a browser.

### 3. ONNX Runtime wasm files
One line, `ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@<installed version>/dist/"`. This avoids a copy step. If the app must work offline, copy the runtime files to `public/ort/` instead.

### 4. One client component: `app/page.tsx` (`"use client"`)
The whole app is this file plus a trimmed `globals.css`. Delete the demo boilerplate.
- `useEffect`: dynamically import `onnxruntime-web` (client only) and create the session from `/model/best.onnx` with the `wasm` execution provider. Then call `getUserMedia({ video: true })` and attach the stream to `<video>`.
- Loop with `requestAnimationFrame`, running one inference at a time (skip a frame while busy):
  1. Letterbox the video frame into a hidden 640×640 canvas. Record the scale and padding.
  2. Read `getImageData`, convert it to a Float32 CHW RGB array divided by 255, and wrap it in `Tensor("float32", data, [1, 3, 640, 640])`.
  3. Call `session.run`. Keep rows with `score > 0.5` (a const named `minimumFaceConfidence`, the calibration knob).
  4. Remove the padding, divide by the scale to get video coordinates, then draw boxes and scores on an overlay `<canvas>` placed absolutely over the `<video>`.
- One status line ("Loading model…", "Running", or an error). Stop the camera on unmount. No FPS counter.

**Output shape to confirm:** the expected output is `[1, 300, 6]`, meaning `x1, y1, x2, y2, score, class` in 640-input pixels (YOLO26 end-to-end, no NMS). The export log was not seen. If the shape is `[1, 5, 8400]`, add a small NMS step in JS. The shape can also be logged in the browser from `session.outputNames` and the result's `dims`.

Files to create or change:
- `React_APP_Face_Detact/app/page.tsx` (the main work)
- `React_APP_Face_Detact/app/globals.css` (minimal styles)
- `React_APP_Face_Detact/public/model/best.onnx`

Skipped on purpose: WebGPU backend, web worker, settings UI. Add them if the FPS is too low on wasm.

## Verification
1. `npm run build` passes.
2. `npm run dev`, then open http://localhost:3000 and allow the camera. Boxes should follow your face.
3. Sanity check: point the camera away from any face. There should be no boxes, or very few. If there are false boxes, raise `minimumFaceConfidence`.

## To resume tomorrow
Open Claude Code in this repo and say: "resume PLAN_Next_Face_Detect_App.md". Run step 1 by hand first if `React_APP_Face_Detact/` does not exist yet.
