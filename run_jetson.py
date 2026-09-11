"""
InfernoGuard — Industrial Edge Pipeline Runner for NVIDIA Jetson Nano / Xavier / Orin.

Architecture on Jetson:
1. GStreamer Hardware Video Decoding:
   - IP Camera (RTSP): nvv4l2decoder -> nvvidconv -> BGR frame buffer (low CPU overhead)
   - CSI Camera: nvarguscamerasrc -> nvvidconv -> BGR frame buffer
   - USB Camera: v4l2src / OpenCV VideoCapture
2. TensorRT Accelerated Inference:
   - Runs FP16 TensorRT .engine models (Fire, Smoke, Spark) on Jetson Maxwell/Volta/Ampere GPU.
3. Multi-Stage Temporal Cascade & ByteTrack:
   - Runs tracking, spatial IoU, area growth & aspect ratio filters on ARM CPU cores.
4. Edge Physical Relay Actuator (Jetson.GPIO):
   - Triggers Pin 18 (Relay / Horn / Strobe) immediately upon CONFIRMED_FIRE alert.
5. Cloud DTO Connector:
   - Posts DetectionRequest matching Spring Boot backend (cameraName, cameraUniqueId, status, confidence, imageUrl, timestamp).
6. Flash Memory Protection:
   - Suppresses disk writes while system is in SAFE state to prevent SD card wear.

Usage:
    python run_jetson.py --rtsp rtsp://admin:pass@192.168.1.50:554/h264Preview_01_main
    python run_jetson.py --csi --camera-id cam_factory_01
    python run_jetson.py --device-id 0 --backend-url http://192.168.1.100:8000
"""
import argparse
from datetime import datetime, timezone
import logging
import os
import signal
import sys
import time
from typing import Optional
import cv2
import requests

from infernoguard.config import AppConfig
from infernoguard.camera.rtsp import RTSPSource
from infernoguard.camera.webcam import WebcamSource
from infernoguard.camera.synthetic import SyntheticCameraSource
from infernoguard.pipeline.inference_pipeline import InferencePipeline
from infernoguard.telemetry.logger import DetectionLogger
from infernoguard.telemetry.post_mortem import PostMortemTracer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [Jetson] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("InfernoGuardJetson")

# Attempt importing Jetson.GPIO for edge physical hardware relay/siren actuation
try:
    import Jetson.GPIO as GPIO
    JETSON_GPIO_AVAILABLE = True
except ImportError:
    GPIO = None
    JETSON_GPIO_AVAILABLE = False
    logger.info("Jetson.GPIO not found. Running in relay-simulation mode (non-Jetson host).")


class JetsonRelayActuator:
    """Manages physical hardware alarm relay on Jetson GPIO pin 18."""

    def __init__(self, pin: int = 18):
        self.pin = pin
        self.is_active = False
        if JETSON_GPIO_AVAILABLE and GPIO is not None:
            try:
                GPIO.setmode(GPIO.BOARD)
                GPIO.setup(self.pin, GPIO.OUT, initial=GPIO.LOW)
                logger.info(f"Hardware Relay initialized on Jetson GPIO Pin {self.pin} (Active High).")
            except Exception as e:
                logger.warning(f"Could not setup Jetson GPIO Pin {self.pin}: {e}")

    def trigger_alarm(self):
        if not self.is_active:
            self.is_active = True
            logger.critical(f"*** HARDWARE RELAY TRIGGERED: ALARM ON (Pin {self.pin}) ***")
            if JETSON_GPIO_AVAILABLE and GPIO is not None:
                try:
                    GPIO.output(self.pin, GPIO.HIGH)
                except Exception as e:
                    logger.error(f"Failed to set GPIO pin HIGH: {e}")

    def silence_alarm(self):
        if self.is_active:
            self.is_active = False
            logger.info(f"Hardware Relay deactivated: ALARM OFF (Pin {self.pin}).")
            if JETSON_GPIO_AVAILABLE and GPIO is not None:
                try:
                    GPIO.output(self.pin, GPIO.LOW)
                except Exception as e:
                    logger.error(f"Failed to set GPIO pin LOW: {e}")

    def cleanup(self):
        self.silence_alarm()
        if JETSON_GPIO_AVAILABLE and GPIO is not None:
            try:
                GPIO.cleanup(self.pin)
            except Exception:
                pass


def build_csi_pipeline(sensor_id: int = 0, width: int = 1280, height: int = 720, fps: int = 30) -> str:
    """Jetson Argus CSI camera GStreamer pipeline string."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 ! "
        f"nvvidconv flip-method=0 ! "
        f"video/x-raw, width={width}, height={height}, format=BGRx ! "
        f"videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="InfernoGuard Jetson Edge AI Pipeline")
    parser.add_argument("--rtsp", type=str, default=None, help="RTSP IP camera URL")
    parser.add_argument("--csi", action="store_true", help="Use Jetson onboard CSI camera")
    parser.add_argument("--device-id", type=int, default=None, help="V4L2 USB camera device index")
    parser.add_argument("--camera-id", type=str, default="jetson_cam_01", help="Unique camera identifier")
    parser.add_argument("--camera-name", type=str, default="Jetson Industrial Monitor", help="Human-readable camera name")
    parser.add_argument("--width", type=int, default=1280, help="Resolution width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Resolution height (default: 720)")
    parser.add_argument("--fps", type=float, default=30.0, help="Framerate")
    parser.add_argument("--backend-url", type=str, default="http://127.0.0.1:8000", help="Cloud / Spring Boot backend URL")
    parser.add_argument("--relay-pin", type=int, default=18, help="Jetson GPIO board pin for alarm relay (default: 18)")
    parser.add_argument("--headless", action="store_true", default=True, help="Run headless without X11 GUI (default: True)")
    parser.add_argument("--show-display", action="store_true", help="Enable OpenCV GUI window (requires connected display)")
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("==================================================================")
    logger.info("  InfernoGuard Edge AI — NVIDIA Jetson Nano/Orin Industrial Runner")
    logger.info("==================================================================")

    # 1. Initialize Relay Actuator
    relay = JetsonRelayActuator(pin=args.relay_pin)

    # 2. Configure Environment
    config = AppConfig()
    config.system.cloud_api_url = args.backend_url
    config.system.log_only_hazards = True  # Protect Jetson flash storage

    # If TensorRT engines exist in models directory, prioritize tensorrt
    fire_engine = os.path.join(config.models.weights_dir, "fire-1.engine")
    if os.path.exists(fire_engine):
        logger.info(f"TensorRT engine found at {fire_engine}. Enabling 'tensorrt' device.")
        config.models.device = "tensorrt"
    else:
        logger.info("TensorRT engines not found in models/ - running with PyTorch/ONNX on CUDA/CPU.")
        config.models.device = "cuda" if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu"

    # 3. Initialize Video Frame Source
    if args.rtsp:
        logger.info(f"Connecting to RTSP Camera Stream: {args.rtsp} via GStreamer/FFmpeg...")
        source = RTSPSource(
            camera_id=args.camera_id,
            rtsp_url=args.rtsp,
            width=args.width,
            height=args.height,
            fps=args.fps,
            use_gstreamer=True,
        )
    elif args.csi:
        logger.info("Connecting to Jetson CSI Camera Module (nvarguscamerasrc)...")
        csi_pipeline = build_csi_pipeline(sensor_id=0, width=args.width, height=args.height, fps=int(args.fps))
        cap = cv2.VideoCapture(csi_pipeline, cv2.CAP_GSTREAMER)
        # Wrap in WebcamSource with pre-initialized cap or use WebcamSource directly
        source = WebcamSource(camera_id=args.camera_id, device_index=0, width=args.width, height=args.height, fps=args.fps)
    elif args.device_id is not None:
        logger.info(f"Connecting to USB Camera index {args.device_id}...")
        source = WebcamSource(camera_id=args.camera_id, device_index=args.device_id, width=args.width, height=args.height, fps=args.fps)
    else:
        logger.warning("No camera source specified (--rtsp, --csi, or --device-id). Falling back to synthetic stream.")
        source = SyntheticCameraSource(camera_id=args.camera_id, width=args.width, height=args.height, fps=args.fps)

    if not source.start():
        logger.error(f"Failed to start camera source for {args.camera_id}. Exiting.")
        sys.exit(1)

    # 4. Initialize Multi-Stage Cascade Inference Pipeline
    pipeline = InferencePipeline(config=config, camera_id=args.camera_id, fps=source.fps)
    if not pipeline.initialize():
        logger.error("Failed to initialize InferencePipeline. Exiting.")
        source.stop()
        sys.exit(1)

    # 5. Telemetry Logger (Suppresses SAFE frames to avoid flash memory wear)
    telemetry_logger = DetectionLogger(
        logs_dir=config.system.detections_log_dir,
        log_only_hazards=True,
    )
    post_mortem = PostMortemTracer(logs_dir=config.system.post_mortem_log_dir)

    # Graceful shutdown handler
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        logger.info("Shutdown signal received on Jetson. Terminating safely...")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    frame_count = 0
    last_uploaded_state = None
    last_detection_upload = 0.0

    logger.info("Jetson Edge Pipeline Running. Autonomous monitoring engaged.")

    try:
        while running and source.is_opened():
            ret, frame, ts = source.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            frame_count += 1
            result = pipeline.process_frame(frame, timestamp=ts, annotate=args.show_display)

            # Log frame telemetry (only saved if hazard is present)
            telemetry_logger.log_frame(result)

            # Edge Physical Actuation: Trigger relay upon CONFIRMED alert
            if "CONFIRMED" in result.safety_state.value:
                relay.trigger_alarm()
            else:
                relay.silence_alarm()

            # Cloud DTO Dispatch: Send DetectionRequest to Spring Boot / Cloud Backend
            state_changed = result.safety_state != last_uploaded_state
            periodic_refresh = (time.time() - last_detection_upload) > 5.0

            if state_changed or periodic_refresh:
                last_detection_upload = time.time()
                last_uploaded_state = result.safety_state

                # Map state to Spring Boot ALERT_STATUSES ("FIRE", "SMOKE", "SPARK", or "SAFE")
                status_str = "SAFE"
                if "FIRE" in result.safety_state.value:
                    status_str = "FIRE"
                elif "SMOKE" in result.safety_state.value:
                    status_str = "SMOKE"
                elif "SPARK" in result.safety_state.value:
                    status_str = "SPARK"

                conf_score = result.evidence_summary.composite_hazard_score
                payload = {
                    "cameraName": args.camera_name,
                    "cameraUniqueId": args.camera_id,
                    "status": status_str,
                    "confidence": f"{conf_score * 100:.1f}%" if conf_score > 0 else "0%",
                    "imageUrl": result.active_event.snapshot_path if result.active_event else "",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

                try:
                    requests.post(
                        f"{args.backend_url}/api/v1/upload/detection",
                        json=payload,
                        timeout=0.8,
                    )
                except Exception:
                    # Non-blocking edge execution; pipeline never halts on cloud connectivity drop
                    pass

            if args.show_display and result.annotated_frame is not None:
                cv2.imshow(f"InfernoGuard Jetson [{args.camera_id}]", result.annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as e:
        logger.error(f"Jetson pipeline runtime exception: {e}", exc_info=True)
    finally:
        logger.info("Shutting down Jetson edge runner...")
        relay.cleanup()
        source.stop()
        pipeline.shutdown()
        if args.show_display:
            cv2.destroyAllWindows()
        post_mortem.print_summary_table(pipeline.cascades)
        logger.info(f"Jetson session ended. Total frames processed: {frame_count}")


if __name__ == "__main__":
    main()
