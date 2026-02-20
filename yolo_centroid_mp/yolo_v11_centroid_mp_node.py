#!/usr/bin/env python3
import os
import time
import queue
import multiprocessing as mp
from datetime import datetime

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

from ament_index_python.packages import get_package_share_directory


def _to_bgr(cv_image: np.ndarray, encoding: str) -> np.ndarray:
    """
    Convert a cv_bridge image (any common ROS encoding) to an 8-bit 3-channel BGR image.

    Handles:
      - Bayer RGGB8
      - RGB8 / BGR8
      - MONO8 / 8UC1
      - MONO16 / 16UC1 (scales to 8-bit)
      - RGBA8 / BGRA8 (drops alpha)
      - Generic grayscale (ndim==2)
    """
    if cv_image is None:
        return None

    enc = (encoding or "").lower()

    # Bayer patterns
    if enc == "bayer_rggb8":
        bgr = cv2.cvtColor(cv_image, cv2.COLOR_BayerRG2BGR)
        return bgr

    # Common 3-channel color
    if enc == "rgb8":
        return cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
    if enc == "bgr8":
        return cv_image

    # Common 4-channel color
    if enc == "rgba8":
        return cv2.cvtColor(cv_image, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)

    # 16-bit grayscale thermal is common (mono16 / 16UC1)
    if enc in ("mono16", "16uc1"):
        # Scale to 8-bit using full range per-frame (robust for thermal)
        if cv_image.dtype != np.uint16:
            cv_image = cv_image.astype(np.uint16, copy=False)

        # Avoid divide-by-zero when image is flat
        minv = int(np.min(cv_image))
        maxv = int(np.max(cv_image))
        if maxv <= minv:
            gray8 = np.zeros_like(cv_image, dtype=np.uint8)
        else:
            # Normalize [min,max] -> [0,255]
            scale = 255.0 / float(maxv - minv)
            gray8 = ((cv_image.astype(np.float32) - float(minv)) * scale).clip(0, 255).astype(np.uint8)

        return cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    # 8-bit grayscale
    if enc in ("mono8", "8uc1") or (cv_image.ndim == 2):
        if cv_image.dtype != np.uint8:
            # Best-effort: scale/clip to 8-bit
            cv_image = np.clip(cv_image, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)

    # Generic fallback: handle by shape/dtype
    if cv_image.ndim == 2:
        if cv_image.dtype != np.uint8:
            cv_image = np.clip(cv_image, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)

    # If it is 3-channel but not uint8, cast safely
    if cv_image.ndim == 3 and cv_image.shape[2] == 3:
        if cv_image.dtype != np.uint8:
            cv_image = np.clip(cv_image, 0, 255).astype(np.uint8)
        return cv_image

    # If it is 4-channel but encoding wasn't provided correctly, drop alpha
    if cv_image.ndim == 3 and cv_image.shape[2] == 4:
        if cv_image.dtype != np.uint8:
            cv_image = np.clip(cv_image, 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv_image, cv2.COLOR_BGRA2BGR)

    # Last resort: return as-is (may fail downstream)
    return cv_image


def yolo_worker(
    model_path: str,
    conf_thres: float,
    device: str,
    img_size: int,
    in_q: mp.Queue,
    out_q: mp.Queue,
    stop_evt: mp.Event,
    save_images: bool,
    save_dir: str,
):
    """
    Worker process:
      - Loads YOLO once
      - Receives (frame_bgr, stamp_ns) from in_q
      - Runs inference with Ultralytics letterbox at imgsz=img_size (no forced square resize in main proc)
      - Outputs: (detections_or_None, "", stamp_ns)
        where detections is a list of dicts:
          [{"cls": int, "cx": float, "cy": float, "nx": float, "ny": float, "conf": float}, ...]
        and nx,ny are normalised w.r.t. the original input frame width/height
    """
    try:
        from ultralytics import YOLO
        import torch
    except Exception as e:
        # If ultralytics/torch missing, report once and exit
        out_q.put(("__error__", f"Import error (ultralytics/torch): {e}", 0))
        return

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model with error handling
    try:
        model = YOLO(model_path)
    except Exception as e:
        out_q.put(("__error__", f"Failed to load model at '{model_path}': {e}", 0))
        return

    # Ensure output directory exists only if needed
    if save_images:
        try:
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:
            out_q.put(("__error__", f"Failed to create save_dir '{save_dir}': {e}", 0))
            # Continue anyway; saving will just be skipped
            save_images = False

    while not stop_evt.is_set():
        try:
            item = in_q.get(timeout=0.1)
        except queue.Empty:
            continue

        if item is None:
            continue

        frame_bgr, stamp_ns = item
        detections = []

        try:
            if frame_bgr is None or frame_bgr.size == 0:
                out_q.put((None, "", stamp_ns))
                continue

            # Original dims for correct normalisation
            h, w = frame_bgr.shape[:2]
            if h <= 0 or w <= 0:
                out_q.put((None, "", stamp_ns))
                continue

            # Ultralytics will letterbox internally to imgsz, preserving aspect
            # Prefer passing device here for best compatibility across versions
            res = model.predict(
                source=frame_bgr,
                imgsz=img_size,
                conf=conf_thres,
                device=device,
                verbose=False,
            )[0]

            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                # xywh in pixels of the ORIGINAL input image
                xywh = boxes.xywh
                cls = boxes.cls if hasattr(boxes, "cls") else None
                conf = boxes.conf if hasattr(boxes, "conf") else None

                if hasattr(xywh, "cpu"):
                    xywh = xywh.cpu().numpy()
                else:
                    xywh = np.asarray(xywh)

                if cls is not None:
                    cls = cls.cpu().numpy() if hasattr(cls, "cpu") else np.asarray(cls)
                if conf is not None:
                    conf = conf.cpu().numpy() if hasattr(conf, "cpu") else np.asarray(conf)

                for i, (cx, cy, _, _) in enumerate(xywh):
                    cx_f = float(cx)
                    cy_f = float(cy)

                    det = {
                        "cls": int(cls[i]) if cls is not None else -1,
                        "cx": cx_f,
                        "cy": cy_f,
                        "nx": cx_f / float(w),
                        "ny": cy_f / float(h),
                        "conf": float(conf[i]) if conf is not None else -1.0,
                    }
                    detections.append(det)

            if save_images:
                annotated = res.plot()
                # Draw centroids for visibility
                for d in detections:
                    px = int(round(d["cx"]))
                    py = int(round(d["cy"]))
                    cv2.circle(annotated, (px, py), 4, (0, 0, 255), -1)

                    # label: cls + conf
                    label = f'{d["cls"]}:{d["conf"]:.2f}'
                    cv2.putText(
                        annotated,
                        label,
                        (px + 6, py - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

                ts = datetime.now().strftime("%Y%m%d_%H%M%S%f")[:-3]
                out_path = os.path.join(save_dir, f"FLIR_{ts}.jpg")
                cv2.imwrite(out_path, annotated)

        except Exception as e:
            out_q.put(("__error__", str(e), stamp_ns))
            continue

        out_q.put((detections if detections else None, "", stamp_ns))


class YOLOv11CentroidMP(Node):
    def __init__(self):
        super().__init__("yolo_v11_centroid_mp")

        # Resolve a default model path from the installed package share.
        # Assumes you install the weights to: share/<package_name>/models/best_model.pt
        # IMPORTANT: node name != package name
        package_name = "yolo_centroid_mp"  # <-- set this to your ROS package name

        pkg_share = get_package_share_directory(package_name)
        default_model_path = os.path.join(pkg_share, "models", "best_model.pt")

        # Parameters
        self.declare_parameter("image_topic", "/flir_camera/image_raw")
        self.declare_parameter("output_topic", "/flir_camera/centroids")
        self.declare_parameter("model_path", default_model_path)
        self.declare_parameter("conf_thres", 0.6)
        self.declare_parameter("device", "auto")  # "auto" | "cpu" | "cuda"
        self.declare_parameter("img_size", 640)   # passed to YOLO imgsz (letterbox), not forced resize
        self.declare_parameter("queue_size", 1)   # keep latest frame only
        self.declare_parameter("save_images", False)
        self.declare_parameter("save_dir", "detections/FLIR")

        image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        output_topic = self.get_parameter("output_topic").get_parameter_value().string_value
        self.model_path = self.get_parameter("model_path").get_parameter_value().string_value
        self.conf_thres = float(self.get_parameter("conf_thres").value)
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.img_size = int(self.get_parameter("img_size").value)
        self.queue_size = int(self.get_parameter("queue_size").value)
        self.save_images = bool(self.get_parameter("save_images").value)
        self.save_dir = self.get_parameter("save_dir").get_parameter_value().string_value

        # Fail fast if model is missing
        if not os.path.isfile(self.model_path):
            msg = (
                f"Model not found: {self.model_path}. "
                f"Expected it at {default_model_path} (package share) or set "
                f"-p model_path:=/abs/path/to/model.pt"
            )
            self.get_logger().error(msg)
            raise FileNotFoundError(msg)

        self.bridge = CvBridge()
        self.pub = self.create_publisher(String, output_topic, 10)

        ctx = mp.get_context("spawn")
        self.in_q = ctx.Queue(maxsize=max(1, self.queue_size))
        self.out_q = ctx.Queue(maxsize=10)
        self.stop_evt = ctx.Event()

        self.worker = ctx.Process(
            target=yolo_worker,
            args=(
                self.model_path,
                self.conf_thres,
                self.device,
                self.img_size,
                self.in_q,
                self.out_q,
                self.stop_evt,
                self.save_images,
                self.save_dir,
            ),
            daemon=True,
        )
        self.worker.start()

        # Detect immediate worker failure
        time.sleep(0.05)
        if not self.worker.is_alive():
            self.get_logger().error("YOLO worker failed to start (process not alive).")
            raise RuntimeError("YOLO worker failed to start.")

        self.sub = self.create_subscription(Image, image_topic, self.image_cb, 10)
        self.timer = self.create_timer(0.01, self.publish_ready_results)

        self.get_logger().info(
            f"Subscribed: {image_topic} | Publishing: {output_topic} | Model: {self.model_path} | imgsz: {self.img_size}"
        )

    def image_cb(self, msg: Image):
        """
        Convert incoming ROS image to BGR uint8 and push latest frame to worker.
        Uses ROS timestamp if available.
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            bgr = _to_bgr(cv_image, msg.encoding)

            if bgr is None or bgr.size == 0:
                return

            # Ensure 3-channel uint8 for YOLO
            if bgr.ndim == 2:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
            elif bgr.ndim == 3 and bgr.shape[2] == 4:
                bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            if bgr.dtype != np.uint8:
                bgr = np.clip(bgr, 0, 255).astype(np.uint8)

            # Use message timestamp (ROS time), fallback to wall time if header absent
            try:
                stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                if stamp_ns <= 0:
                    stamp_ns = int(time.time() * 1e9)
            except Exception:
                stamp_ns = int(time.time() * 1e9)

            # Push latest frame only
            try:
                self.in_q.put_nowait((bgr, stamp_ns))
            except queue.Full:
                try:
                    _ = self.in_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.in_q.put_nowait((bgr, stamp_ns))
                except queue.Full:
                    pass

        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")

    def publish_ready_results(self):
        """
        Drain worker output queue and publish detections.
        Publishes a String of either:
          - "None"
          - a list of dicts: [{"cls":..,"cx":..,"cy":..,"nx":..,"ny":..,"conf":..}, ...]
        """
        while True:
            try:
                payload, err, stamp_ns = self.out_q.get_nowait()
            except queue.Empty:
                break

            if payload == "__error__":
                self.get_logger().error(f"Worker inference error: {err}")
                continue

            msg = String()
            msg.data = str(payload) if payload is not None else "None"
            self.pub.publish(msg)

    def destroy_node(self):
        # Ensure worker exits cleanly
        try:
            self.stop_evt.set()
            if hasattr(self, "worker") and self.worker.is_alive():
                self.worker.join(timeout=1.0)
                if self.worker.is_alive():
                    self.worker.terminate()
                    self.worker.join(timeout=0.5)
        except Exception:
            pass

        super().destroy_node()


def main(args=None):
    mp.set_start_method("spawn", force=True)

    rclpy.init(args=args)
    node = None
    try:
        node = YOLOv11CentroidMP()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
