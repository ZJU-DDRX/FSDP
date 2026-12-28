# FSDP (Hu et al., "Fast and Safe Data-Driven Overtaking Trajectory Planning for Head-to-Head Autonomous
# Racing Competitions", IROS 2025) with the ForzaETH race_stack simulator, ROS 1 Noetic, CPU only, headless.
#
# Build:   docker build -t osrr/zju-ddrx__fsdp:demo .
#
# Demo:    docker run --rm --cpuset-cpus=1,3 osrr/zju-ddrx__fsdp:demo          (about 20 minutes)
#          docker run --rm --cpuset-cpus=1,3 -v <out>:/out -e OUT_DIR=/out osrr/zju-ddrx__fsdp:demo
#          Pin two free cores (CPU 1 must be one of them, fsdp.launch asks for it); do not limit with --cpus only:
#          with a quota of 2 CPUs the simulator ran at 0.8 of its nominal rate. <out> must be writable for every user.
#          Map "f" of the race_stack, ego raceline speed x0.8, opponent x0.43 (S_max = 53.8 %, paper Fig. 5).
#          Runs FSDP and the Predictive Spliner, records the topics, evaluates Table II and the planner
#          time of Table IV and ends with "[demo] RESULT: PASS|FAIL".
#          With the released settings our runs ended with FAIL (success rate); -e SOLVER=osqp uses the other solver.
#          env: see docker/run_demo.sh (PLANNERS, SESSIONS, EVENTS, DURATION, SOLVER, OUT_DIR, ...)
#
# The race_stack is pinned to a3d85ba (14 Apr 2025, ros-noetic branch): the last commit that still has the
# SIM car configuration (stack_master/config/SIM) which this repository's README asks for
# (racecar_version:=SIM), and that does not need acados for the controller.

FROM ros:noetic-ros-base-focal

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# The image's ROS apt source (snapshots.ros.org) answers 403: use packages.ros.org with the current key.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        git build-essential python3-pip python3-catkin-tools libeigen3-dev \
        ros-noetic-tf ros-noetic-tf-conversions ros-noetic-tf2-ros ros-noetic-tf2-geometry-msgs \
        ros-noetic-ackermann-msgs ros-noetic-interactive-markers ros-noetic-joy ros-noetic-map-server \
        ros-noetic-cv-bridge ros-noetic-image-transport ros-noetic-dynamic-reconfigure \
        ros-noetic-rospy-message-converter ros-noetic-xacro ros-noetic-robot-state-publisher \
        ros-noetic-visualization-msgs ros-noetic-nav-msgs ros-noetic-sensor-msgs \
    && rm -rf /var/lib/apt/lists/*

# Python packages: the versions of the race_stack's requirements.txt where it pins them; scikit-learn >= 1.3
# (last for Python 3.8), older versions return a 2-D GP mean and the Predictive Spliner's GP node dies.
RUN pip3 install --no-cache-dir "pip<24.1" "setuptools>=61,<65" wheel \
    && pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==1.13.1 \
    && pip3 install --no-cache-dir numpy==1.21.6 scipy==1.6.3 scikit-learn==1.3.2 pandas==1.3.5 \
        matplotlib==3.5.3 gpytorch==1.8.1 pybind11==2.10.4 tqdm==4.66.4 openpyxl==3.1.2 \
        ipywidgets==8.1.2

ENV RACE_STACK_COMMIT=a3d85ba
WORKDIR /ws/src
RUN git clone --filter=blob:none -b ros-noetic https://github.com/ForzaETH/race_stack.git race_stack \
    && cd race_stack && git checkout -q ${RACE_STACK_COMMIT} \
    && git submodule update --init base_system/f110-simulator planner/predictive-spliner \
        f110_utils/libs/ccma \
    && pip3 install --no-cache-dir ./f110_utils/libs/ccma \
    && rm -rf perception state_estimation system_identification/on_track_sys_id sensors .git

# Imported by src/mpc and src/common. osqp is not listed in package.xml, README or BUILD.md, nor in the
# requirements of the race_stack; casadi is installed only by the Docker base image of the race_stack.
RUN pip3 install --no-cache-dir osqp==0.6.3 casadi==3.6.5 numpy==1.21.6

COPY . /ws/src/race_stack/planner/fsdp

# The sectors of map "f" are compiled into the two sector tuners (race_stack: stack_master/scripts).
RUN cd /ws/src/race_stack \
    && cp stack_master/maps/f/speed_scaling.yaml f110_utils/nodes/sector_tuner/cfg/ \
    && cp stack_master/maps/f/ot_sectors.yaml f110_utils/nodes/overtaking_sector_tuner/cfg/

RUN cd /ws && . /opt/ros/noetic/setup.bash && catkin init \
    && catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && catkin build -j2 -p2 --no-status fsdp predictive_spliner spliner state_machine controller \
        stack_master f1tenth_simulator frenet_conversion frenet_conversion_server \
        frenet_odom_republisher obstacle_publisher sector_tuner overtaking_sector_tuner \
        gb_optimizer steering_lookup \
    && chmod +x /ws/src/race_stack/planner/fsdp/docker/*.py /ws/src/race_stack/planner/fsdp/docker/*.sh

# The simulator's tire parameters exist only for the commit above; fail early if they are missing.
RUN test -f /ws/src/race_stack/stack_master/config/SIM/SIM_pacejka.yaml \
    && . /ws/devel/setup.bash \
    && ls -d $(find /ws -name "mpc_builder*.so") \
    && python3 -c "from common.qp_fit import QPFit; from mpc.mpc_tracking_controller_ca import MPC_Tracking_Controller, mpc_builder; print('fsdp imports OK', mpc_builder.__file__)"

# The GP node writes Excel files to the absolute path /f110_utils/nodes/sgp_monitor/data (package sgp_monitor
# is not public); without write access it dies at the first K-means update.
RUN useradd -m -u 1000 racer && mkdir -p /f110_utils/nodes/sgp_monitor/data && chown -R racer /f110_utils \
    && chown racer /ws/src/race_stack/planner/fsdp/src/mpc/mpc_tracking_controller_ca.py  # for SOLVER=osqp
ENV ROSCONSOLE_STDOUT_LINE_BUFFERED=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1
USER racer
WORKDIR /home/racer
CMD ["/ws/src/race_stack/planner/fsdp/docker/run_demo.sh"]
