# InfernoGuard — Production Edge Inference, Common Pipeline & Cloud Architecture

InfernoGuard is a dual-tier (Edge Jetson Nano / Cloud GCP / Mobile Client) AI early warning system for **fire**, **smoke**, and **spark** hazard detection.

## Key Features

1. **Exact Cascade Replication**:
   - Per-class confidence gating (Fire: 0.40, Smoke: 0.55, Spark: 0.25)
   - Size-plausibility filter (0.3% - 85% area; Spark explicitly skips)
   - Multi-band HSV color plausibility (vectorized inRange)
   - Supervision ByteTrack multi-object tracking
   - 2.0s rolling temporal confirmation window (>=60% persistence, >=1% area growth for fire/smoke, >=1% diagonal displacement for spark)
   - Spark high-res adaptive ROI zoom for reflective artifact suppression
2. **Hardware Agnostic Common Pipeline**:
   - Seamlessly accepts Webcam (with Windows DirectShow), RTSP IP cameras, or Synthetic test feeds.
   - Decoupled model runtime (`PyTorchDetector` for PC dev, `TensorRTDetector` for Jetson Nano).
3. **Dual-Layer State Model**:
   - `DeviceState`: ONLINE, DEGRADED, OFFLINE, CAMERA_OFFLINE, INFERENCE_FAILURE
   - `SafetyState`: SAFE, SMOKE_SUSPECTED, SMOKE_CONFIRMED, SPARK_SUSPECTED, SPARK_CONFIRMED, FIRE_SUSPECTED, FIRE_CONFIRMED, ALERT_ACTIVE, RECOVERY
4. **Offline Resilience**:
   - Local siren / audio chime alert works 100% offline without cloud dependency.
   - SQLite offline event buffer retains incidents and auto-syncs when connectivity resumes.
   - Circular evidence buffer records 5s pre-event + 5s post-event MP4 incident videos and JPEG snapshots.
5. **FastAPI Cloud Backend**:
   - Compatible with `fireguardAI-main` React Native mobile client.
   - Endpoints: `/api/auth/register`, `/api/auth/login`, `/api/v1/live/detection/camera`, `/api/v1/detection/my/history`, `/api/v1/notification/token`.
   - Real-time WebSocket streaming on `/api/v1/ws`.

---

## Quickstart

### 1. Run Real-Time Webcam Detection
```bash
python run_webcam.py
```
Options:
- Flip feed: `python run_webcam.py --mirror`
- Select camera index: `python run_webcam.py --device-id 1`
- Synthetic test mode: `python run_webcam.py --synthetic`
- Headless test: `python run_webcam.py --synthetic --headless --max-frames 100`

### 2. Run the Cloud Backend Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive documentation: `http://localhost:8000/docs`

### 3. Run Benchmark
```bash
python deployment/benchmark.py --frames 100 --synthetic
```

### 4. Run Test Suite
```bash
pytest tests/ -v
```
