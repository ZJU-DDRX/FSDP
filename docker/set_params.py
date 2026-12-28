#!/usr/bin/env python3
"""Set the ego speed scale and switch the overtaking sectors, as the README does with rqt_reconfigure."""
import argparse

import rospy
from dynamic_reconfigure.client import Client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ego-scale", type=float, default=0.8)
    parser.add_argument("--overtaking", type=int, default=1)
    args = parser.parse_args(rospy.myargv()[1:])
    rospy.init_node("demo_set_params")
    speed = Client("/dyn_sector_server", timeout=60)
    print("[demo] speed sectors:", speed.update_configuration(
        {"global_limit": args.ego_scale, "Sector0": args.ego_scale}))
    sectors = Client("/ot_dyn_sector_server", timeout=60)
    config = sectors.get_configuration(timeout=30)
    flags = {k: bool(args.overtaking) for k in config if k.startswith("Overtaking_sector")}
    print("[demo] overtaking sectors:", sectors.update_configuration(flags))


if __name__ == "__main__":
    main()
