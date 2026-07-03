"""Perception-only lane-detection node for live D3-G testing.

Subscribes to the camera, runs the shared lane_core pipeline, and publishes a
debug overlay image plus periodic lane-state logs. It NEVER publishes /control
or commands the vehicle. Intended to run alongside MANUAL joystick driving so
the driver can watch lane detection on the real track.

Topics:
  sub : /camera/image/compressed  (sensor_msgs/CompressedImage)
  pub : /lane/debug/compressed    (sensor_msgs/CompressedImage)  # overlay
Params:
  mode (M1..M6) + per-axis overrides (roi_top_frac, split_ref, heading_method,
  min_aspect, min_length, dynamic_roi, per_lane_conf, use_median, do_polyfit),
  debug_scale, jpeg_quality, log_hz.
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

from opencv.lane_core import LanePipeline, make_cfg


class LaneDetectNode(Node):
    def __init__(self):
        super().__init__('lane_detect_node')

        self.declare_parameter('subscribe_topic', '/camera/image/compressed')
        self.declare_parameter('debug_topic', '/lane/debug/compressed')
        self.declare_parameter('mode', 'M2')
        self.declare_parameter('jpeg_quality', 80)
        self.declare_parameter('debug_scale', 2.0)
        self.declare_parameter('log_hz', 2.0)
        self.declare_parameter('publish_debug', True)
        # per-axis overrides (use sentinel to mean "unset -> preset default")
        self.declare_parameter('roi_top_frac', -1.0)
        self.declare_parameter('split_ref', '')
        self.declare_parameter('heading_method', '')
        self.declare_parameter('min_aspect', -1.0)
        self.declare_parameter('min_length', -1.0)
        self.declare_parameter('dynamic_roi', False)
        self.declare_parameter('per_lane_conf', False)
        self.declare_parameter('use_median', False)
        self.declare_parameter('do_polyfit', False)

        gp = self.get_parameter
        subscribe_topic = str(gp('subscribe_topic').value)
        self.debug_topic = str(gp('debug_topic').value)
        mode = str(gp('mode').value)
        self.jpeg_quality = int(gp('jpeg_quality').value)
        self.debug_scale = float(gp('debug_scale').value)
        self.log_hz = float(gp('log_hz').value)
        self.publish_debug = bool(gp('publish_debug').value)

        overrides = {}
        if float(gp('roi_top_frac').value) >= 0:
            overrides['roi_top_frac'] = float(gp('roi_top_frac').value)
        if str(gp('split_ref').value):
            overrides['split_ref'] = str(gp('split_ref').value)
        if str(gp('heading_method').value):
            overrides['heading_method'] = str(gp('heading_method').value)
        if float(gp('min_aspect').value) >= 0:
            overrides['min_aspect'] = float(gp('min_aspect').value)
        if float(gp('min_length').value) >= 0:
            overrides['min_length'] = float(gp('min_length').value)
        if bool(gp('dynamic_roi').value):
            overrides['dynamic_roi'] = True
        if bool(gp('per_lane_conf').value):
            overrides['per_lane_conf'] = True
        if bool(gp('use_median').value):
            overrides['use_median'] = True
        if bool(gp('do_polyfit').value):
            overrides['do_polyfit'] = True

        self.cfg = make_cfg(mode, **overrides)
        self.pipeline = LanePipeline(self.cfg)

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10,
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
        )
        self.sub = self.create_subscription(
            CompressedImage, subscribe_topic, self.image_callback, image_qos)
        self.debug_pub = self.create_publisher(CompressedImage, self.debug_topic, image_qos)

        self._last_log = self.get_clock().now()
        self._log_period = 1.0 / self.log_hz if self.log_hz > 0 else 0.0

        self.get_logger().info(
            f'lane_detect_node: sub={subscribe_topic} debug={self.debug_topic} '
            f'mode={self.cfg.name} overrides={overrides} publish_debug={self.publish_debug} '
            '(perception-only; never publishes /control)'
        )

    def image_callback(self, msg: CompressedImage):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warning('Failed to decode compressed image')
            return

        overlay, state = self.pipeline.process(frame)

        if self.publish_debug:
            out = overlay
            if self.debug_scale and self.debug_scale != 1.0:
                out = cv2.resize(out, None, fx=self.debug_scale, fy=self.debug_scale,
                                 interpolation=cv2.INTER_NEAREST)
            ok, enc = cv2.imencode('.jpg', out, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                out_msg = CompressedImage()
                out_msg.header.stamp = msg.header.stamp
                out_msg.header.frame_id = 'lane_debug'
                out_msg.format = 'jpeg'
                out_msg.data = enc.tobytes()
                self.debug_pub.publish(out_msg)

        self._maybe_log(state)

    def _maybe_log(self, s):
        if self._log_period <= 0.0:
            return
        now = self.get_clock().now()
        if (now - self._last_log).nanoseconds / 1e9 < self._log_period:
            return
        self._last_log = now

        def f(v):
            return f'{v:+.2f}' if isinstance(v, (int, float)) else 'n/a'
        self.get_logger().info(
            f"[lane] state={s['state']} center={f(s['center_error'])} ema={f(s['ema'])} "
            f"heading={f(s['heading'])}[{s['heading_label']}] conf={s['confidence']:.2f} "
            f"L/R={s['left_conf']:.2f}/{s['right_conf']:.2f}"
            + (' FALLBACK' if s['used_fallback'] else '')
        )


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
