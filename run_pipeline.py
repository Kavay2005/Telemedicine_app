"""
InfernoGuard Universal Pipeline Launcher.
Supports any camera source type: webcam, rtsp, synthetic, or video file.
Usage:
    python run_pipeline.py --source synthetic
    python run_pipeline.py --source webcam --device-id 0
    python run_pipeline.py --source rtsp --url rtsp://...
"""
import argparse
import logging
import sys
import time
import cv2

from infernoguard.config import AppConfig
from infernoguard.camera import WebcamSource, RTSPSource, SyntheticCameraSource
from infernoguard.pipeline.inference_pipeline import InferencePipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("UniversalRunner")


def main():
    parser = argparse.ArgumentParser(description="InfernoGuard Universal Pipeline Runner")
    parser.add_argument("--source", choices=["webcam", "rtsp", "synthetic"], default="synthetic")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--url", type=str, default="")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    config = AppConfig()

    if args.source == "webcam":
        source = WebcamSource(camera_id="cam_01", device_index=args.device_id)
    elif args.source == "rtsp":
        if not args.url:
            print("Error: --url is required for RTSP source.")
            sys.exit(1)
        source = RTSPSource(camera_id="cam_01", rtsp_url=args.url)
    else:
        source = SyntheticCameraSource(camera_id="synthetic_01", simulate_hazard=True)

    if not source.start():
        logger.error("Failed to start camera source.")
        sys.exit(1)

    pipeline = InferencePipeline(config, camera_id=source.camera_id, fps=source.fps)
    if not pipeline.initialize():
        logger.error("Failed to initialize inference pipeline.")
        sys.exit(1)

    window_name = f"InfernoGuard [{source.camera_id}]"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_count = 0
    try:
        while source.is_opened():
            ret, frame, ts = source.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            result = pipeline.process_frame(frame, timestamp=ts, annotate=not args.headless)

            if not args.headless and result.annotated_frame is not None:
                cv2.imshow(window_name, result.annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break

            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        source.stop()
        pipeline.shutdown()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
