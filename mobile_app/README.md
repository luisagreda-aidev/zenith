# Zenith-MedFound · Edge Clinical Studio (Web PWA + Capacitor Android/iOS)

On-device medical image classification and real-time occlusion saliency localization (**100% local, zero cloud upload**) powered by **ONNX Runtime Web (WebGPU + WebAssembly SIMD)** and **Capacitor 6**.

## Capabilities

- **Zero-Cloud Privacy:** Images never leave the phone or browser. Normalization (`224×224`, RGB `[-1, 1]`), ONNX inference, and `5×5` occlusion ROI localization run inside a dedicated Module Web Worker.
- **All 12/12 MedMNIST+ Modalities & 3 Model Families:**
  - `Zenith v5 (297K · 548× compressed)` bundled offline for 6 flagship modalities (`BloodMNIST`, `DermaMNIST`, `RetinaMNIST`, `PneumoniaMNIST`, `BreastMNIST`, `OrganAMNIST`).
  - `Zenith v5.5 (1.23M + DomainRand · SOTA)` and `ConvNeXt-MF (251K)` + remaining 6 modalities (`PathMNIST`, `OCTMNIST`, `ChestMNIST`, `OrganCMNIST`, `OrganSMNIST`, `TissueMNIST`) loaded on-demand from [Hugging Face](https://huggingface.co/luisagreda-aidev/zenith-medfound) and persisted via the Cache API for full Airplane Mode operation.
- **Real On-Device Detection Highlighting (ROI):** Computes a genuine `5×5` sliding-patch occlusion sensitivity map over the active ONNX model to draw smooth bilinear attention heatmaps (`Clinical`, `Inferno`, `Viridis`) and diagnostic corner-bracket ROI bounding boxes around peak discriminative anatomy.
- **Official Held-Out Test Validation:** Includes 36 real class-stratified images strictly from the official MedMNIST+ `test` splits (`public/samples/manifest.json`) plus a live **Auditar Test Set** batch benchmark measuring real on-device accuracy, latency (`ms/img`), and `FPS`.

## Quickstart (Web / Mobile PWA)

```bash
# 1. Stage local offline ONNX models & official test samples (from repo root)
python scripts/extract_mobile_test_samples.py

# 2. Install & build (uses pure-WASM esbuild-wasm — zero native DLL issues on Windows)
cd mobile_app
npm install
npm run build

# 3. Serve locally (open on your phone over Wi-Fi using HOST=0.0.0.0)
HOST=0.0.0.0 PORT=5173 npm run preview
```

## Build Native Android / iOS App with Capacitor

```bash
cd mobile_app

# Android (requires Android Studio / Android SDK)
npx cap add android
npm run cap:sync
npx cap open android

# iOS (requires macOS + Xcode)
npx cap add ios
npm run cap:sync
npx cap open ios
```

## Clinical Disclaimer

Released under the MIT License for academic research, benchmarking, and edge-AI engineering (DOI [`10.5281/zenodo.25131443`](https://doi.org/10.5281/zenodo.25131443)). Not a certified medical device (FDA/CE).
