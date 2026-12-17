# Face Detection model using fine-tuning

Fine-tune YOLO26-nano to detect faces, then test the exported ONNX model live in the browser.

## 1. Training: `NoteBook/face-detection-mode-using-fine-tuning.ipynb` (main focus)
- The notebook fine-tunes `yolo26n.pt` on a single class (`face`) and was run on Kaggle.
- Settings: 50 epochs, imgsz 1024, batch 16.
- Results are in `Model_Out/Train-2/`: curves, confusion matrix, sample batches, `results.csv`, `args.yaml`.
- Weights: `Model_Out/Train-2/waights/best.pt`. The ONNX export is `Model_Out/Train-2/ONIX/best.onnx`.

| Metric (epoch 50) | Value |
|---|---|
| Precision | 0.837 |
| Recall | 0.615 |
| mAP50 | 0.709 |
| mAP50-95 | 0.376 |

Best epoch is 42 (mAP50 0.716, mAP50-95 0.380). Recall is the weak spot, so some faces will be missed.

## 2. Testing: `react_app_face_detact/` (Next.js webcam app)
The app opens the webcam and draws boxes around faces in real time. The model runs in the browser with `onnxruntime-web`, with no backend.

Setup, run by hand. `public/model/` and `public/ort/` are git-ignored, so copy them in:
```bash
cd react_app_face_detact
npm install
mkdir -p public/model public/ort
cp ../Model_Out/Train-2/ONIX/best.onnx public/model/best_1024.onnx
cp ../Model_Out/Train-2/ONIX/best_640.onnx public/model/best_640.onnx
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{mjs,wasm} public/ort/
npm run dev      # open http://localhost:3000 and allow the camera
```

Two models, one switch button in the app:
- **640** (`best_640.onnx`, default): faster, but weaker on small or far faces.
- **1024** (`best.onnx`, copied as `best_1024.onnx`): more accurate, but slow in the browser.

How it works (`app/page.tsx`):
- The model input size is set by the chosen model (`modelInputSize`, 640 or 1024). Each video frame is letterboxed to that size.
- The ONNX output is `[1, 5, N]` (N is 21504 at 1024, 8400 at 640), which is `centerX, centerY, width, height, score` for each candidate. There is no built-in NMS, so the page filters by `minimumFaceConfidence` (0.5) and does NMS in JS (`maximumOverlapBetweenFaces`, 0.45).
- Tuning: raise `minimumFaceConfidence` if you see false boxes. Lower `maximumOverlapBetweenFaces` if one face gets several boxes.

### Note: "This page is slowing down Zen"
The 1024 model froze the tab when it ran on the main thread, and Zen showed "This page is slowing down Zen". The fix is `onnxRuntime.env.wasm.proxy = true` in `app/page.tsx`, which runs inference in a worker so the page stays responsive. It does not make the model faster, so expect a low update rate at 1024.

If it is still too slow, use the 640 model or the WebGPU backend.
