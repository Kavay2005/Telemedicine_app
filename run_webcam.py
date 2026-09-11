"""
InfernoGuard — Real-Time Webcam Runner & Cloud API Connector.
Executes the unified inference pipeline on a local PC webcam or video source.
Directly connects to local & cloud APIs as in fire_application.

Usage:
    python run_webcam.py
    python run_webcam.py --mirror --device-id 0
    python run_webcam.py --synthetic --max-frames 200
"""
import argparse
import logging
import signal
import sys
import time
from datetime import datetime, timezone
import cv2
import requests

from infernoguard.config import AppConfig
from infernoguard.camera import WebcamSource, SyntheticCameraSource
from infernoguard.pipeline.inference_pipeline import InferencePipeline
from infernoguard.telemetry.logger import DetectionLogger
from infernoguard.telemetry.post_mortem import PostMortemTracer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("InfernoGuardWebcam")


def parse_args():
    parser = argparse.ArgumentParser(description="InfernoGuard Real-Time Webcam Runner")
    parser.add_argument("--camera", "--device-id", dest="device_id", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--camera-name", type=str, default="Webcam Camera", help="Descriptive camera name")
    parser.add_argument("--camera-id", type=str, default="webcam_01", help="Unique camera identifier")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--fps", type=float, default=30.0, help="Capture target framerate")
    parser.add_argument("--mirror", action="store_true", help="Mirror video feed horizontally")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic procedural generator")
    parser.add_argument("--headless", action="store_true", help="Run without opening OpenCV GUI window")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8000", help="Cloud / Backend API base URL")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device ('cpu', 'cuda')")
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("Initializing InfernoGuard AI Detection System...")

    # Load configuration
    config = AppConfig()
    config.system.cloud_api_url = args.api_url
    config.models.device = args.device

    # Initialize Camera Source
    camera_id = args.camera_id
    if args.synthetic:
        logger.info("Starting SyntheticCameraSource (synthetic hazard simulation)...")
        source = SyntheticCameraSource(
            camera_id=camera_id,
            width=args.width,
            height=args.height,
            fps=args.fps,
            simulate_hazard=True,
            hazard_type="fire",
        )
        source.start()
    else:
        logger.info(f"Connecting to physical webcam index {args.device_id}...")
        source = WebcamSource(
            camera_id=camera_id,
            device_index=args.device_id,
            width=args.width,
            height=args.height,
            fps=args.fps,
            mirror=args.mirror,
        )
        if not source.start():
            logger.warning(f"Could not open physical webcam {args.device_id}. Falling back to SyntheticCameraSource.")
            source = SyntheticCameraSource(
                camera_id=camera_id,
                width=args.width,
                height=args.height,
                fps=args.fps,
                simulate_hazard=True,
                hazard_type="fire",
            )
            source.start()

    # Initialize Pipeline
    pipeline = InferencePipeline(config=config, camera_id=camera_id, fps=source.fps)
    if not pipeline.initialize():
        logger.error("Failed to initialize pipeline.")
        sys.exit(1)

    # Telemetry and Funnel Tracer
    telemetry_logger = DetectionLogger(
        logs_dir=config.system.detections_log_dir,
        log_only_hazards=config.system.log_only_hazards,
    )
    post_mortem = PostMortemTracer(logs_dir=config.system.post_mortem_log_dir)

    # Graceful exit signal handler
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        logger.info("Shutdown signal received (Ctrl+C). Exiting cleanly...")
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    window_title = f"InfernoGuard Real-Time HUD [{camera_id}]"
    if not args.headless:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, args.width, args.height)

    logger.info("Pipeline active! Press [q] or [ESC] to quit | [p] to view Funnel Metrics")
    frame_count = 0
    last_api_heartbeat = 0.0
    last_uploaded_state = None
    last_detection_upload = 0.0

    try:
        while running and source.is_opened():
            ret, frame, ts = source.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            result = pipeline.process_frame(frame, timestamp=ts, annotate=not args.headless)

            # Automate forensic snapshot capture whenever any detection occurs
            image_url = result.active_event.snapshot_path if result.active_event and result.active_event.snapshot_path else ""
            is_detected = (result.safety_state.value != "SAFE" or result.evidence_summary.composite_hazard_score > 0.0)
            if is_detected:
                snapshot_frame = result.annotated_frame if result.annotated_frame is not None else frame
                hazard_tag = "fire" if "FIRE" in result.safety_state.value else ("smoke" if "SMOKE" in result.safety_state.value else "hazard")
                snap_path = pipeline.event_engine.evidence_manager.capture_snapshot(
                    snapshot_frame, f"detection_{camera_id}_{frame_count}", hazard_tag
                )
                if snap_path:
                    image_url = snap_path

            # Log frame telemetry (saved to CSV and JSONL only if hazard present)
            telemetry_logger.log_frame(
                result,
                camera_name=args.camera_name,
                camera_unique_id=camera_id,
                image_url=image_url,
            )

            # Dispatch DetectionRequest to backend (/api/v1/upload/detection)
            # Matches Spring Boot DetectionRequest DTO
            should_upload = False
            if result.safety_state != last_uploaded_state:
                should_upload = True
                last_uploaded_state = result.safety_state
            elif time.time() - last_detection_upload > 5.0:
                should_upload = True

            if should_upload:
                last_detection_upload = time.time()
                status_str = "SAFE"
                if "FIRE" in result.safety_state.value or result.evidence_summary.confirmed_fire_count > 0:
                    status_str = "FIRE"
                elif "SMOKE" in result.safety_state.value or result.evidence_summary.confirmed_smoke_count > 0:
                    status_str = "SMOKE"
                elif "SPARK" in result.safety_state.value or result.evidence_summary.confirmed_spark_count > 0:
                    status_str = "SPARK"
                elif result.safety_state.value != "SAFE":
                    status_str = result.safety_state.value

                conf_val = result.evidence_summary.composite_hazard_score
                detection_payload = {
                    "cameraName": args.camera_name,
                    "cameraUniqueId": camera_id,
                    "status": status_str,
                    "confidence": f"{conf_val * 100:.1f}%" if conf_val > 0 else "0.0%",
                    "imageUrl": image_url,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    requests.post(
                        f"{args.api_url}/api/v1/upload/detection",
                        json=detection_payload,
                        timeout=1.0,
                    )
                except Exception:
                    pass

            if not args.headless and result.annotated_frame is not None:
                cv2.imshow(window_title, result.annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    logger.info("User requested quit from OpenCV window.")
                    break
                elif key in (ord("p"), ord("P")):
                    post_mortem.print_summary_table(pipeline.cascades)
                elif key in (ord("s"), ord("S")):
                    path = pipeline.event_engine.evidence_manager.capture_snapshot(
                        frame, f"manual_{frame_count}", "user"
                    )
                    logger.info(f"Manual snapshot saved: {path}")

            if args.max_frames is not None and frame_count >= args.max_frames:
                logger.info(f"Reached target {args.max_frames} frames. Exiting cleanly.")
                break

    except Exception as e:
        logger.error(f"Unexpected exception in main loop: {e}", exc_info=True)
    finally:
        logger.info("Stopping source and pipeline...")
        source.stop()
        pipeline.shutdown()
        if not args.headless:
            cv2.destroyAllWindows()

        # Print final post-mortem cascade funnel table
        post_mortem.print_summary_table(pipeline.cascades)
        logger.info(f"InfernoGuard session finished. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
