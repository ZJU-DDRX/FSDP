#!/usr/bin/env python3
"""Virtual opponent on the race line whose detections carry Gaussian noise (paper Section IV-B1).

The paper does not give the noise level: NOISE_D [m] and NOISE_V [m/s] set the standard deviations.
"""
import argparse
import os

import numpy as np
import rospy
from f110_msgs.msg import Obstacle, ObstacleArray, WpntArray


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=0.43)
    args = parser.parse_args(rospy.myargv()[1:])
    noise_d = float(os.environ.get("NOISE_D", 0.05))
    noise_v = float(os.environ.get("NOISE_V", 0.1))
    rng = np.random.default_rng(int(os.environ.get("SEED", 0)))
    rospy.init_node("noisy_opponent")
    pub = rospy.Publisher("/perception/obstacles", ObstacleArray, queue_size=10)
    wpnts = rospy.wait_for_message("/global_waypoints", WpntArray).wpnts
    s_ref = np.array([w.s_m for w in wpnts])
    v_ref = np.array([w.vx_mps for w in wpnts]) * args.scale
    length, s, rate = s_ref[-1], float(os.environ.get("START_S", 40)), rospy.Rate(50)
    previous = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        now = rospy.Time.now()
        v = float(np.interp(s, s_ref, v_ref))
        s = (s + v * (now.to_sec() - previous)) % length
        previous = now.to_sec()
        o = Obstacle(id=1, s_center=s, d_center=rng.normal(0, noise_d), vs=v + rng.normal(0, noise_v))
        o.s_start, o.s_end = (s - 0.25) % length, (s + 0.25) % length
        o.d_right, o.d_left = o.d_center - 0.1, o.d_center + 0.1
        msg = ObstacleArray(obstacles=[o])
        msg.header.stamp, msg.header.frame_id = now, "frenet"
        pub.publish(msg)
        rate.sleep()


if __name__ == "__main__":
    main()
