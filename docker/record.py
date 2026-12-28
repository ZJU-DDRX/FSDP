#!/usr/bin/env python3
"""Record one head-to-head session; stops after --events decided encounters or --duration seconds."""
import argparse
import time

import numpy as np
import rospy
from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import ObstacleArray, OpponentTrajectory, OTWpntArray, WpntArray
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32, String
from tf.transformations import quaternion_from_euler

import evaluate

KEYS = ("odom", "frenet", "obstacle", "drive", "state", "wall", "latency", "detector")


class Recorder:
    def __init__(self, waypoints):
        self.data = {k: [] for k in KEYS}
        self.predictions, self.baseline, self.plans = [], [], []
        self.resets = 0
        self.wpnts = waypoints
        self.length = waypoints[-1].s_m
        self.pose_pub = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1)
        sub = rospy.Subscriber
        sub("/car_state/odom", Odometry, lambda m: self.add("odom", (
            m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x,
            m.twist.twist.linear.y), m.header.stamp))
        sub("/car_state/odom_frenet", Odometry, lambda m: self.add("frenet", (
            m.pose.pose.position.x, m.pose.pose.position.y), m.header.stamp))
        sub("/perception/obstacles", ObstacleArray, self.obstacle_cb)
        sub("/vesc/high_level/ackermann_cmd_mux/input/nav_1", AckermannDriveStamped,
            lambda m: self.add("drive", (m.drive.speed, m.drive.steering_angle)))
        sub("/state_machine", String, lambda m: self.add("state", (
            evaluate.STATES.index(m.data) if m.data in evaluate.STATES else -1,)))
        sub("/wall_collision", Bool, lambda m: self.add("wall", (float(m.data),)))
        sub("/opponent_collision", Bool, lambda m: self.add("detector", (float(m.data),)))
        for topic in ("/planner/pspliner_sqp/latency", "/planner/avoidance/latency"):
            sub(topic, Float32, lambda m: self.add("latency", (m.data,)))
        sub("/planner/avoidance/otwpnts", OTWpntArray, self.plan_cb)
        sub("/opponent_trajectory", OpponentTrajectory, self.prediction_cb, self.predictions)
        sub("/opponent_trajectory_baseline", OpponentTrajectory, self.prediction_cb, self.baseline)

    def add(self, key, values, stamp=None):
        self.data[key].append(((stamp or rospy.Time.now()).to_sec(),) + tuple(values))

    def obstacle_cb(self, msg):
        if msg.obstacles:
            o = msg.obstacles[0]
            self.add("obstacle", (o.s_center, o.d_center, o.vs), msg.header.stamp)

    def plan_cb(self, msg):
        """Planned overtaking path, one row (time, s, d, v) per way-point."""
        now = rospy.Time.now().to_sec()
        if msg.wpnts:
            self.plans.append(np.array([(now, w.s_m, w.d_m, w.vx_mps) for w in msg.wpnts]))

    @staticmethod
    def prediction_cb(msg, store):
        store.append(np.array([[rospy.Time.now().to_sec(), msg.lap_count, w.s_m, w.d_m,
                                w.x_m, w.y_m, w.proj_vs_mps] for w in msg.oppwpnts]))

    def arrays(self):
        rec = {k: np.array(v, dtype=float) for k, v in self.data.items()}
        rec["track_length"] = np.array(self.length)
        rec["resets"] = np.array(self.resets)
        return rec

    def reset_pose(self):
        """Put a car that is stuck at the wall back on the race line, 10 m behind the opponent."""
        s_opp = self.data["obstacle"][-1][1] if self.data["obstacle"] else 0.0
        k = int(np.argmin([abs(w.s_m - (s_opp - 10.0) % self.length) for w in self.wpnts[:-1]]))
        a, b = self.wpnts[k], self.wpnts[(k + 1) % (len(self.wpnts) - 1)]
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = rospy.Time.now()
        msg.pose.pose.position.x, msg.pose.pose.position.y = a.x_m, a.y_m
        q = quaternion_from_euler(0, 0, np.arctan2(b.y_m - a.y_m, b.x_m - a.x_m))
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = q[2], q[3]
        self.pose_pub.publish(msg)
        self.resets += 1
        print(f"[demo] car stuck, pose reset to s={a.s_m:.1f} m", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--events", type=int, default=11)
    args = parser.parse_args(rospy.myargv()[1:])
    rospy.init_node("demo_recorder")
    rec = Recorder(rospy.wait_for_message("/global_waypoints", WpntArray, timeout=60).wpnts)
    start, wall = rospy.get_time(), time.time()
    moved = start
    count = -1
    while rospy.get_time() - start < args.duration and not rospy.is_shutdown():
        rospy.sleep(2.0)
        speeds = [row[3] for row in rec.data["odom"][-150:]]
        if speeds and max(np.abs(speeds)) > 0.3:
            moved = rospy.get_time()
        elif rospy.get_time() - moved > 4.0:
            rec.reset_pose()
            moved = rospy.get_time()
        if len(rec.data["obstacle"]) < 200 or not rec.data["state"]:
            continue
        found = evaluate.events(rec.arrays())
        if len(found) != count:
            count = len(found)
            last = found[-1] if found else None
            print(f"[demo] {rospy.get_time() - start:5.0f} s: {count} events, last: {last},"
                  f" rates {evaluate.rates(rec.arrays())}", flush=True)
        if count >= args.events:
            break
    arrays = rec.arrays()
    arrays["wall_seconds"] = np.array(time.time() - wall)
    arrays["sim_seconds"] = np.array(rospy.get_time() - start)
    for name in ("predictions", "baseline"):
        store = getattr(rec, name)
        arrays[name] = np.array(store) if store else np.zeros((0, 0, 7))
    arrays["plan"] = np.concatenate(rec.plans) if rec.plans else np.zeros((0, 4))
    np.savez_compressed(args.out, **arrays)
    print(f"[demo] {arrays['sim_seconds']:.0f} s simulated in {arrays['wall_seconds']:.0f} s")
    print("[demo] rates (achieved/nominal):", evaluate.rates(arrays), flush=True)


if __name__ == "__main__":
    main()
