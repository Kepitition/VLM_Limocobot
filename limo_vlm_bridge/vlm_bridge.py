#!/usr/bin/env python3
"""Robot side of the VLM go-to-object test (ROBOT_API.md, robot-api-1).

Polls the Thor server; on `capture` sends one camera frame; on `drive` (Drive pressed, or Auto) checks the goal
and sends it to Nav2 in odom; on `turn` (a search step: Turn pressed, or Auto) turns 30 deg left with Nav2 Spin,
waits until the robot is still and reports `turned` (the server then asks for a new frame); on `motion` (action
version: do_motion pressed, or Auto) drives a circle / star / snake around the object as Nav2 waypoints in odom;
on `stop` cancels. Never moves without a `drive`, `turn` or `motion`, and never captures while moving.
Every frame carries the phase the server asked for ("approach" by default, or "arrived").

    python3 vlm_bridge.py [--dry-run] [--server http://127.0.0.1:8765]
"""
import argparse
import collections
import datetime
import json
import math
import os
import threading
import time
from typing import Optional

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, Spin
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from bridge_core import (MAX_APPROACH_STEPS, MAX_SEARCH_TURNS, MIN_TURN_RAD, MOTION_RADIUS_M, SEARCH_TURN_RAD,
                         SearchCounter,
                         check_drive, check_motion, check_turn, encode_png, goal_base_to_odom, image_to_numpy,
                         is_still, nearest_by_stamp, plan_motion, pose_delta, transform_to_mat)
from thor_client import API, ThorClient, ThorUnavailable

RGB_SHAPE = (480, 640, 3)
DEPTH_SHAPE = (400, 640)


def stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def tf_to_mat(tf) -> np.ndarray:
    t, q = tf.transform.translation, tf.transform.rotation
    return transform_to_mat((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


class Bridge(Node):
    def __init__(self, args):
        super().__init__("vlm_bridge")
        self.args = args
        self.status_client = ThorClient(args.server)   # frames + status (poll has its own client)
        self.status_lock = threading.Lock()
        self.lock = threading.Lock()
        self.color_waiter = None        # (t_cmd, Event, [msg]) while a capture waits for a fresh colour frame
        self.depth_buf = collections.deque(maxlen=30)
        self.cam_info: Optional[CameraInfo] = None
        self.last_req_id: Optional[str] = None
        self.last_T_odom_base: Optional[np.ndarray] = None
        self.last_dir: Optional[str] = None
        self.goal_handle = None
        self.cancel_requested = False
        self.driving_req: Optional[str] = None   # req_id while the robot drives or turns (incl. settling)
        self.motion: Optional[str] = None        # "drive" | "turn" | "motion"
        self.drive_t0 = 0.0
        self.search = SearchCounter()            # search turns per instruction (search_id)
        self.steps = SearchCounter()             # approach drives per instruction
        self.plan = None                         # motion: (name, [(x, y, yaw) odom], index, t0)
        self.turn_ctx = None                     # (search_id, turn number, T_odom_base before the turn)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.spin = ActionClient(self, Spin, "spin")   # Nav2 recoveries server (Foxy)
        self.create_subscription(Image, "/camera/color/image_raw", self.on_color, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self.on_info, qos_profile_sensor_data)

    # --- topics -------------------------------------------------------------------------------
    def on_color(self, msg: Image):
        with self.lock:
            w = self.color_waiter
            if w and not w[1].is_set() and time.time() > w[0]:
                w[2].append(msg)
                w[1].set()

    def on_depth(self, msg: Image):
        with self.lock:
            self.depth_buf.append((stamp_s(msg.header.stamp), msg))

    def on_info(self, msg: CameraInfo):
        self.cam_info = msg

    # --- status / logging ---------------------------------------------------------------------
    def status(self, req_id, state, detail=""):
        self.get_logger().info("[%s] %s %s" % (req_id, state, detail))
        if self.last_dir and req_id == self.last_req_id:
            with open(os.path.join(self.last_dir, "events.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.time(), "state": state, "detail": detail}) + "\n")
        try:
            with self.status_lock:
                self.status_client.post_status(req_id, state, detail)
        except ThorUnavailable as e:
            self.get_logger().warn("status not delivered: %s" % e)

    def current_T_odom_base(self, at: Optional[Time] = None) -> Optional[np.ndarray]:
        try:
            tf = self.tf_buffer.lookup_transform("odom", "base_link", at or Time(), timeout=Duration(seconds=0.5))
            return tf_to_mat(tf)
        except Exception as e:  # noqa: BLE001  (tf2 raises several types)
            self.get_logger().warn("TF odom->base_link: %s" % e)
            return None

    # --- capture ------------------------------------------------------------------------------
    def capture(self, cmd: dict):
        req_id, instruction = cmd.get("req_id"), cmd.get("instruction", "")
        phase = cmd.get("phase") if cmd.get("phase") in ("approach", "arrived") else "approach"
        if self.driving_req:
            return self.status(req_id, "capture_failed", "robot is moving (%s %s); press Stop first"
                               % (self.motion, self.driving_req))
        self.status(req_id, "capturing", "[%s] %s" % (phase, instruction))
        ev, box = threading.Event(), []
        with self.lock:
            self.color_waiter = (time.time(), ev, box)
        got = ev.wait(self.args.capture_timeout)
        with self.lock:
            self.color_waiter = None
        if not got:
            return self.status(req_id, "capture_failed", "no colour image on /camera/color/image_raw within %.0f s"
                               % self.args.capture_timeout)
        cmsg = box[0]
        t_rgb = stamp_s(cmsg.header.stamp)
        time.sleep(0.15)  # let the matching depth frame arrive
        with self.lock:
            dbuf = list(self.depth_buf)
            dmsg = nearest_by_stamp(t_rgb, dbuf, self.args.max_depth_dt)
        if dmsg is None:
            if not dbuf:
                why = "no depth frames received at all"
            else:   # say what we had: a stale buffer (no new depth) looks different from an offset clock
                near = min(abs(s - t_rgb) for s, _ in dbuf)
                why = "nearest %.2f s away; %d depth frames buffered, newest %.1f s older than the colour frame" % (
                    near, len(dbuf), t_rgb - max(s for s, _ in dbuf))
            return self.status(req_id, "capture_failed", "no depth frame within %.2f s of the colour frame (%s)"
                               % (self.args.max_depth_dt, why))
        if self.cam_info is None:
            return self.status(req_id, "capture_failed", "no /camera/color/camera_info")
        try:
            rgb = image_to_numpy(cmsg.encoding, cmsg.height, cmsg.width, cmsg.step, cmsg.data, cmsg.is_bigendian)
            depth = image_to_numpy(dmsg.encoding, dmsg.height, dmsg.width, dmsg.step, dmsg.data, dmsg.is_bigendian)
        except ValueError as e:
            return self.status(req_id, "capture_failed", str(e))
        if rgb.shape != RGB_SHAPE or depth.shape != DEPTH_SHAPE:
            return self.status(req_id, "capture_failed", "unexpected image sizes: rgb %s, depth %s (want %s, %s)"
                               % (rgb.shape, depth.shape, RGB_SHAPE, DEPTH_SHAPE))
        cam_frame = cmsg.header.frame_id or "camera_color_optical_frame"
        try:
            T_base_cam = tf_to_mat(self.tf_buffer.lookup_transform("base_link", cam_frame, Time(),
                                                                   timeout=Duration(seconds=0.5)))
        except Exception as e:  # noqa: BLE001
            return self.status(req_id, "capture_failed", "TF base_link->%s: %s" % (cam_frame, e))
        T_odom_base = self.current_T_odom_base(Time.from_msg(cmsg.header.stamp))
        if T_odom_base is None:   # robot is standing still, so the latest pose is the same pose
            T_odom_base = self.current_T_odom_base()
        if T_odom_base is None:
            return self.status(req_id, "capture_failed", "no TF odom->base_link (is the base driver running?)")
        meta = {"req_id": req_id, "instruction": instruction, "K": [float(v) for v in self.cam_info.k],
                "T_base_cam": T_base_cam.tolist(), "T_odom_base": T_odom_base.tolist(),
                "stamp_rgb": t_rgb, "stamp_depth": stamp_s(dmsg.header.stamp), "camera_frame": cam_frame,
                "phase": phase, "api": API}
        rgb_png, depth_png = encode_png(rgb), encode_png(depth)
        d = os.path.join(self.args.runs_dir, datetime.date.today().isoformat(),
                         "%s_%s" % (datetime.datetime.now().strftime("%H%M%S"), req_id))
        os.makedirs(d, exist_ok=True)
        for name, data in (("rgb.png", rgb_png), ("depth.png", depth_png)):
            with open(os.path.join(d, name), "wb") as f:
                f.write(data)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        with self.lock:
            self.last_req_id, self.last_T_odom_base, self.last_dir = req_id, T_odom_base, d
        try:
            with self.status_lock:
                self.status_client.post_frame(meta, rgb_png, depth_png)
        except ThorUnavailable as e:
            with self.lock:
                self.last_req_id = None
            return self.status(req_id, "capture_failed", "frame not delivered: %s" % e)
        self.status(req_id, "sent", "depth dt %.3f s, saved %s" % (abs(meta["stamp_depth"] - t_rgb), d))

    # --- drive / stop -------------------------------------------------------------------------
    def drive(self, cmd: dict):
        req_id = cmd.get("req_id")
        if self.driving_req:
            return self.status(req_id, "refused", "already moving (%s %s)" % (self.motion, self.driving_req))
        if self.last_dir and req_id == self.last_req_id:   # every Drive press, in order
            with open(os.path.join(self.last_dir, "goals.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.time(), "goal": cmd.get("goal")}) + "\n")
        now = self.current_T_odom_base()
        moved = pose_delta(self.last_T_odom_base, now) if (now is not None and self.last_T_odom_base is not None) \
            else None
        search_id = cmd.get("search_id") or req_id
        ok, reason = check_drive(cmd, self.last_req_id, moved, self.nav.server_is_ready(),
                                 self.steps.done_for(search_id))
        if not ok:
            return self.status(req_id, "refused", reason)
        g = cmd["goal"]
        gx, gy, gyaw = goal_base_to_odom(self.last_T_odom_base, float(g["x"]), float(g["y"]), float(g["yaw"]))
        desc = "odom goal (%.2f, %.2f, %.1f deg) = base_link (%.2f, %.2f, %.1f deg)" % (
            gx, gy, math.degrees(gyaw), g["x"], g["y"], math.degrees(g["yaw"]))
        if self.args.dry_run:
            return self.status(req_id, "refused", "dry run: would send " + desc)
        pose = PoseStamped()
        pose.header.frame_id = "odom"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = gx, gy
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
        goal = NavigateToPose.Goal()
        goal.pose = pose
        n = self.steps.record(search_id)
        self.driving_req, self.motion, self.drive_t0, self.cancel_requested = req_id, "drive", time.time(), False
        self.status(req_id, "driving", "step %d/%d: %s" % (n, MAX_APPROACH_STEPS, desc))
        self.nav.send_goal_async(goal).add_done_callback(lambda f: self.on_goal_response(req_id, f))

    # --- motion at the object (action version) -----------------------------------------------
    def do_motion(self, cmd: dict):
        req_id = cmd.get("req_id")
        if self.driving_req:
            return self.status(req_id, "refused", "already moving (%s %s)" % (self.motion, self.driving_req))
        now = self.current_T_odom_base()
        moved = pose_delta(self.last_T_odom_base, now) if (now is not None and self.last_T_odom_base is not None) \
            else None
        ok, reason = check_motion(cmd, self.last_req_id, moved, self.args.dry_run or self.nav.server_is_ready())
        if not ok:
            return self.status(req_id, "refused", reason)
        g = cmd["goal"]
        name = g["motion"]
        cx, cy, _ = goal_base_to_odom(self.last_T_odom_base, float(g["center"][0]), float(g["center"][1]), 0.0)
        try:
            wps = plan_motion(name, (now[0, 3], now[1, 3]), (cx, cy), self.args.motion_radius)
        except ValueError as e:
            return self.status(req_id, "refused", str(e))
        r = math.hypot(cx - now[0, 3], cy - now[1, 3])
        desc = "%s, radius %.2f m, around odom (%.2f, %.2f) = base_link (%.2f, %.2f) [%s], %.2f m away, %d waypoints" % (
            name, self.args.motion_radius, cx, cy, g["center"][0], g["center"][1], g.get("center_source"), r, len(wps))
        if self.last_dir and req_id == self.last_req_id:
            with open(os.path.join(self.last_dir, "goals.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.time(), "motion": name, "goal": g, "waypoints_odom": wps}) + "\n")
        if self.args.dry_run:
            return self.status(req_id, "refused", "dry run: would do " + desc + ": " + ", ".join(
                "(%.2f, %.2f)" % (w[0], w[1]) for w in wps))
        self.driving_req, self.motion, self.cancel_requested = req_id, "motion", False
        self.plan = [name, wps, 0, time.time()]
        self.status(req_id, "moving", desc)
        self.send_waypoint(req_id)

    def send_waypoint(self, req_id):
        name, wps, i, _ = self.plan
        x, y, yaw = wps[i]
        pose = PoseStamped()
        pose.header.frame_id = "odom"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        goal = NavigateToPose.Goal()
        goal.pose = pose
        self.drive_t0 = time.time()
        self.nav.send_goal_async(goal).add_done_callback(lambda f: self.on_goal_response(req_id, f))

    def on_motion_result(self, req_id, st):
        name, wps, i, t0 = self.plan
        if st == GoalStatus.STATUS_SUCCEEDED and not self.cancel_requested:
            if i + 1 < len(wps):
                self.plan[2] = i + 1
                self.status(req_id, "moving", "%s waypoint %d/%d reached" % (name, i + 1, len(wps)))
                return self.send_waypoint(req_id)
            self.driving_req, self.motion, self.plan = None, None, None
            return self.status(req_id, "motion_done", "%s done: %d waypoints in %.1f s" % (
                name, len(wps), time.time() - t0))
        self.driving_req, self.motion, self.plan = None, None, None
        if st == GoalStatus.STATUS_CANCELED or self.cancel_requested:
            return self.status(req_id, "stopped", "%s stopped at waypoint %d/%d" % (name, i + 1, len(wps)))
        self.status(req_id, "failed", "%s stopped: Nav2 status %d at waypoint %d/%d" % (name, st, i + 1, len(wps)))

    # --- search turn ------------------------------------------------------------------------
    def turn(self, cmd: dict):
        req_id = cmd.get("req_id")
        if self.driving_req:
            return self.status(req_id, "refused", "already moving (%s %s)" % (self.motion, self.driving_req))
        search_id = cmd.get("search_id") or req_id
        done = self.search.done_for(search_id)
        ok, reason = check_turn(cmd, self.last_req_id, done, self.args.dry_run or self.spin.server_is_ready())
        if not ok:
            return self.status(req_id, "refused", reason)
        start = self.current_T_odom_base()
        if start is None:
            return self.status(req_id, "refused", "robot pose unknown")
        n = done + 1
        if self.args.dry_run:   # count it so the search loop and the 12-turn limit can be tested without moving
            self.search.record(search_id)
            return self.status(req_id, "turned", "dry run: did not move (turn %d/%d counted)" % (n, MAX_SEARCH_TURNS))
        goal = Spin.Goal()
        goal.target_yaw = float(SEARCH_TURN_RAD)   # positive = left (counter-clockwise)
        self.driving_req, self.motion, self.drive_t0, self.cancel_requested = req_id, "turn", time.time(), False
        self.turn_ctx = (search_id, n, start)
        self.status(req_id, "turning", "search turn %d/%d: %.0f deg left" % (n, MAX_SEARCH_TURNS,
                                                                            math.degrees(SEARCH_TURN_RAD)))
        self.spin.send_goal_async(goal).add_done_callback(lambda f: self.on_goal_response(req_id, f))

    def after_turn(self, req_id):
        """Runs in its own thread (TF keeps updating): wait until the robot is still, then report the turn."""
        search_id, n, start = self.turn_ctx
        time.sleep(self.args.settle)
        still, prev, t_end = False, self.current_T_odom_base(), time.time() + 3.0
        while time.time() < t_end and not self.cancel_requested:
            time.sleep(0.2)
            cur = self.current_T_odom_base()
            if prev is not None and cur is not None and is_still(prev, cur):
                still = True
                break
            prev = cur
        end = self.current_T_odom_base()
        self.search.record(search_id)   # it moved, so it counts towards the 12
        self.driving_req, self.motion, self.turn_ctx = None, None, None
        if self.cancel_requested:
            return self.status(req_id, "stopped", "stopped after the turn")
        if end is None:
            return self.status(req_id, "failed", "robot pose unknown after the turn")
        dyaw = pose_delta(start, end)[1]
        if dyaw < MIN_TURN_RAD:
            return self.status(req_id, "failed", "turn %d/%d: turned only %.0f deg (Spin stops early when an obstacle "
                               "is close)" % (n, MAX_SEARCH_TURNS, math.degrees(dyaw)))
        if not still:
            return self.status(req_id, "failed", "turn %d/%d: robot did not stand still within 3 s" % (n, MAX_SEARCH_TURNS))
        self.status(req_id, "turned", "turn %d/%d: %.1f deg in %.1f s, still" % (
            n, MAX_SEARCH_TURNS, math.degrees(dyaw), time.time() - self.drive_t0))

    def on_goal_response(self, req_id, fut):
        handle = fut.result()
        if not handle.accepted:
            what = "%s waypoint %d" % (self.plan[0], self.plan[2] + 1) if self.motion == "motion" else "the goal"
            self.driving_req, self.motion, self.plan = None, None, None
            return self.status(req_id, "failed", "Nav2 rejected " + what)
        self.goal_handle = handle
        if self.cancel_requested:   # Stop arrived before Nav2 accepted the goal
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(lambda f: self.on_result(req_id, f))

    def on_result(self, req_id, fut):
        st = fut.result().status
        self.goal_handle = None
        if self.motion == "motion":
            return self.on_motion_result(req_id, st)
        if self.motion == "turn":
            if st == GoalStatus.STATUS_SUCCEEDED:   # driving_req stays set until the robot is still
                return threading.Thread(target=self.after_turn, args=(req_id,), daemon=True).start()
            self.search.record(self.turn_ctx[0])
            self.driving_req, self.motion, self.turn_ctx = None, None, None
            if st == GoalStatus.STATUS_CANCELED:
                return self.status(req_id, "stopped", "turn cancelled")
            return self.status(req_id, "failed", "Spin finished with status %d" % st)
        self.driving_req, self.motion = None, None
        if st == GoalStatus.STATUS_SUCCEEDED:
            self.status(req_id, "arrived", "Nav2 succeeded in %.1f s" % (time.time() - self.drive_t0))
        elif st == GoalStatus.STATUS_CANCELED:
            self.status(req_id, "stopped", "goal cancelled")
        else:
            self.status(req_id, "failed", "Nav2 finished with status %d" % st)

    def stop(self, why="stop"):
        if self.driving_req is None:
            return self.status(self.last_req_id, "stopped", "nothing to stop")
        self.cancel_requested = True   # before Nav2 accepts: on_goal_response cancels; while settling: after_turn
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        self.status(self.driving_req, "stopped", "cancel sent (%s)" % why)

    # --- main loop ----------------------------------------------------------------------------
    def run(self):
        poller = ThorClient(self.args.server)
        announced = False
        while rclpy.ok():
            if not announced:
                try:
                    with self.status_lock:
                        self.status_client.post_status(None, "ready", "dry run" if self.args.dry_run else "live")
                    announced = True
                    self.get_logger().info("connected to %s" % self.args.server)
                except ThorUnavailable as e:
                    self.get_logger().warn("server not reachable (%s); retrying in 2 s" % e)
                    time.sleep(2)
                    continue
            limit = {"turn": self.args.turn_timeout, "motion": self.args.waypoint_timeout}.get(
                self.motion, self.args.nav_timeout)
            if self.driving_req and not self.cancel_requested and time.time() - self.drive_t0 > limit:
                self.stop("timeout after %.0f s" % limit)
            try:
                cmd = poller.poll(2 if self.driving_req else 20)
            except ThorUnavailable as e:
                self.get_logger().warn("poll failed (%s); retrying in 2 s" % e)
                announced = False
                time.sleep(2)
                continue
            kind = cmd.get("cmd")
            if kind == "capture":
                self.capture(cmd)
            elif kind == "drive":
                self.drive(cmd)
            elif kind == "turn":
                self.turn(cmd)
            elif kind == "motion":
                self.do_motion(cmd)
            elif kind == "stop":
                self.stop()
            elif kind != "none":
                self.get_logger().warn("unknown command %r" % cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--dry-run", action="store_true", help="never send a Nav2 goal; report what would be sent")
    ap.add_argument("--runs-dir", default=os.path.expanduser("~/limo_vlm_bridge/runs"))
    ap.add_argument("--max-depth-dt", type=float, default=0.1)
    ap.add_argument("--capture-timeout", type=float, default=3.0)
    ap.add_argument("--nav-timeout", type=float, default=120.0)
    ap.add_argument("--turn-timeout", type=float, default=20.0)
    ap.add_argument("--waypoint-timeout", type=float, default=45.0, help="per motion waypoint (s)")
    ap.add_argument("--motion-radius", type=float, default=MOTION_RADIUS_M, help="circle/star/snake radius (m)")
    ap.add_argument("--settle", type=float, default=0.5, help="wait after a turn before checking it is still (s)")
    args = ap.parse_args()
    rclpy.init()
    node = Bridge(args)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node.goal_handle is not None:
            node.goal_handle.cancel_goal_async()
            time.sleep(0.3)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
