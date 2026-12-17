"use client";
import { useEffect, useRef, useState } from "react";
import type { InferenceSession } from "onnxruntime-web/wasm";

const minimumFaceConfidence = 0.5; // calibration knob: raise it if you see false boxes
const maximumOverlapBetweenFaces = 0.45; // boxes overlapping more than this count as the same face

export default function Page() {
  const videoElement = useRef<HTMLVideoElement>(null);
  const faceBoxesCanvas = useRef<HTMLCanvasElement>(null);
  const [modelInputSize, setModelInputSize] = useState(640); // 640 is faster, 1024 is more accurate. Must match the size the .onnx was exported at
  const [statusMessage, setStatusMessage] = useState("Loading ONNX runtime...");
  const [isCameraOn, setIsCameraOn] = useState(true);
  const [isDetecting, setIsDetecting] = useState(true);
  const isDetectingNow = useRef(true); // the detection loop reads this, because it cannot see new state
  const loadedModelSessions = useRef<Record<number, InferenceSession>>({}); // one per model size, so turning the camera on or switching back does not reload the model

  useEffect(() => {
    if (!isCameraOn) return;
    let isPageOpen = true;
    let cameraStream: MediaStream | undefined;

    async function startFaceDetection() {
      const onnxRuntime = await import("onnxruntime-web/wasm");
      onnxRuntime.env.wasm.wasmPaths = "/ort/";
      onnxRuntime.env.wasm.proxy = true; // run the model in a worker so the page stays responsive
      setStatusMessage(`Creating ${modelInputSize} model session (can take a while)...`);
      const modelSession = (loadedModelSessions.current[modelInputSize] ??= await onnxRuntime.InferenceSession.create(`/model/best_${modelInputSize}.onnx`, { executionProviders: ["wasm"] }));
      setStatusMessage("Model ready. Waiting for camera permission, check the browser prompt...");
      cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
      const video = videoElement.current!;
      video.srcObject = cameraStream;
      await video.play();
      setStatusMessage(isDetectingNow.current ? `Running (${modelInputSize} model)` : "Detection stopped");

      const modelInputCanvas = document.createElement("canvas");
      modelInputCanvas.width = modelInputCanvas.height = modelInputSize;
      const modelInputDrawing = modelInputCanvas.getContext("2d", { willReadFrequently: true })!;
      const boxesDrawing = faceBoxesCanvas.current!.getContext("2d")!;

      while (isPageOpen) {
        if (!isDetectingNow.current) {
          boxesDrawing.clearRect(0, 0, faceBoxesCanvas.current!.width, faceBoxesCanvas.current!.height);
          await new Promise(requestAnimationFrame);
          continue;
        }
        const scaleFromVideoToModel = modelInputSize / Math.max(video.videoWidth, video.videoHeight);
        const paddingLeft = (modelInputSize - video.videoWidth * scaleFromVideoToModel) / 2;
        const paddingTop = (modelInputSize - video.videoHeight * scaleFromVideoToModel) / 2;
        modelInputDrawing.fillStyle = "#727272";
        modelInputDrawing.fillRect(0, 0, modelInputSize, modelInputSize);
        modelInputDrawing.drawImage(video, paddingLeft, paddingTop, video.videoWidth * scaleFromVideoToModel, video.videoHeight * scaleFromVideoToModel);

        const pixels = modelInputDrawing.getImageData(0, 0, modelInputSize, modelInputSize).data;
        const pixelCount = modelInputSize * modelInputSize;
        const inputNumbers = new Float32Array(3 * pixelCount);
        for (let pixelIndex = 0; pixelIndex < pixelCount; pixelIndex++)
          for (let colorChannel = 0; colorChannel < 3; colorChannel++)
            inputNumbers[colorChannel * pixelCount + pixelIndex] = pixels[pixelIndex * 4 + colorChannel] / 255;

        const modelResult = await modelSession.run({ [modelSession.inputNames[0]]: new onnxRuntime.Tensor("float32", inputNumbers, [1, 3, modelInputSize, modelInputSize]) });
        const modelOutput = modelResult[modelSession.outputNames[0]];
        const candidateCount = modelOutput.dims[2];
        const outputNumbers = modelOutput.data as Float32Array; // rows: centerX, centerY, width, height, score
        const candidateFaces = [];
        for (let candidateIndex = 0; candidateIndex < candidateCount; candidateIndex++) {
          const confidence = outputNumbers[4 * candidateCount + candidateIndex];
          if (confidence < minimumFaceConfidence) continue;
          const [centerX, centerY, width, height] = [0, 1, 2, 3].map((row) => outputNumbers[row * candidateCount + candidateIndex]);
          candidateFaces.push({ left: centerX - width / 2, top: centerY - height / 2, right: centerX + width / 2, bottom: centerY + height / 2, confidence });
        }
        candidateFaces.sort((first, second) => second.confidence - first.confidence);
        const detectedFaces: typeof candidateFaces = [];
        for (const candidate of candidateFaces) {
          const overlapsKeptFace = detectedFaces.some((kept) => {
            const overlapWidth = Math.min(kept.right, candidate.right) - Math.max(kept.left, candidate.left);
            const overlapHeight = Math.min(kept.bottom, candidate.bottom) - Math.max(kept.top, candidate.top);
            if (overlapWidth <= 0 || overlapHeight <= 0) return false;
            const overlapArea = overlapWidth * overlapHeight;
            const unionArea = (kept.right - kept.left) * (kept.bottom - kept.top) + (candidate.right - candidate.left) * (candidate.bottom - candidate.top) - overlapArea;
            return overlapArea / unionArea > maximumOverlapBetweenFaces;
          });
          if (!overlapsKeptFace) detectedFaces.push(candidate);
        }

        faceBoxesCanvas.current!.width = video.videoWidth;
        faceBoxesCanvas.current!.height = video.videoHeight;
        boxesDrawing.strokeStyle = "lime";
        boxesDrawing.fillStyle = "lime";
        boxesDrawing.lineWidth = 3;
        boxesDrawing.font = "20px sans-serif";
        for (const { left, top, right, bottom, confidence } of detectedFaces) {
          const boxLeft = (left - paddingLeft) / scaleFromVideoToModel;
          const boxTop = (top - paddingTop) / scaleFromVideoToModel;
          boxesDrawing.strokeRect(boxLeft, boxTop, (right - left) / scaleFromVideoToModel, (bottom - top) / scaleFromVideoToModel);
          boxesDrawing.fillText(confidence.toFixed(2), boxLeft, boxTop - 6);
        }
      }
    }

    startFaceDetection().catch((error) => isPageOpen && setStatusMessage(`Error: ${error.message}`));
    return () => {
      isPageOpen = false;
      cameraStream?.getTracks().forEach((track) => track.stop());
      if (videoElement.current) videoElement.current.srcObject = null;
    };
  }, [isCameraOn, modelInputSize]);

  function toggleCamera() {
    setStatusMessage(isCameraOn ? "Camera off" : "Starting camera...");
    setIsCameraOn(!isCameraOn);
  }

  function toggleDetection() {
    isDetectingNow.current = !isDetecting;
    setIsDetecting(!isDetecting);
    setStatusMessage(isDetecting ? "Detection stopped" : `Running (${modelInputSize} model)`);
  }

  return (
    <main>
      <p>{statusMessage}</p>
      <button onClick={toggleCamera}>{isCameraOn ? "Turn camera off" : "Turn camera on"}</button>
      <button onClick={toggleDetection} disabled={!isCameraOn}>{isDetecting ? "Stop detection" : "Start detection"}</button>
      <button onClick={() => setModelInputSize(modelInputSize === 640 ? 1024 : 640)} disabled={!isCameraOn}>
        {modelInputSize === 640 ? "Switch to 1024 model (more accurate)" : "Switch to 640 model (faster)"}
      </button>
      <div className="cameraBox">
        <video ref={videoElement} muted playsInline />
        <canvas ref={faceBoxesCanvas} />
      </div>
    </main>
  );
}
