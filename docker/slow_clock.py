#!/usr/bin/env python3
"""Publish /clock at a fraction of real time so that all nodes keep their nominal rates on few CPUs."""
import sys
import time

import rospy
from rosgraph_msgs.msg import Clock


def main():
    factor, wall_rate = float(sys.argv[1]), 200.0
    rospy.init_node("slow_clock", disable_rostime=True)
    pub = rospy.Publisher("/clock", Clock, queue_size=1)
    start_wall, start_sim = time.monotonic(), 1000.0
    tick = 0
    while not rospy.is_shutdown():
        pub.publish(Clock(rospy.Time.from_sec(start_sim + factor * (time.monotonic() - start_wall))))
        tick += 1
        time.sleep(max(0.0, start_wall + tick / wall_rate - time.monotonic()))


if __name__ == "__main__":
    main()
