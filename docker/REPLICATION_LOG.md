---
venue: IROS
year: 2025
repo: ZJU-DDRX__FSDP
url: https://github.com/ZJU-DDRX/FSDP
commit: c538567
paper: "FSDP: Fast and Safe Data-Driven Overtaking Trajectory Planning for Head-to-Head Autonomous Racing Competitions"
languages: Python, C++
ros: noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/session.sh, docker/solver_osqp.patch, docker/record.py, docker/evaluate.py, docker/report.py, docker/set_params.py, docker/slow_clock.py, docker/noisy_opponent.py, docker/prediction.sh, docker/prediction.py, docker/headless_base.launch, docker/headless_h2h.launch
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: "none to download; map f and the simulator come from the public ForzaETH race_stack (commit a3d85ba)"
demo: "Head-to-head sessions in the race_stack simulator (map f, ego race line x0.8, opponent x0.43), FSDP and Predictive Spliner, comparison with Tables II and IV"
run_command: "docker build -t osrr/zju-ddrx__fsdp:demo . && docker run --rm --cpuset-cpus=1,3 osrr/zju-ddrx__fsdp:demo"
result: partial
result_detail: "race_stack simulator, map f, ego x0.8, opponent at 53.8 % of the ego speed, 22 encounters per planner in real time: FSDP 14/22 = 63.6 % success (paper 90.9 %; preset limit 81.8 % missed), Predictive Spliner 13/22 = 59.1 % (81.8 %). FSDP l 21.2 m, T 3.93 s (22.7, 4.85), steering rate 0.37 rad/s against 0.58 (0.40, 0.50), planner time 60 % lower than the baseline (paper 74 %). Predicted path error with a noisy opponent 63 % lower than the baseline (paper 64 %)"
fixes: "race_stack pinned to the last commit with the SIM car; osqp and casadi installed (osqp is not listed as a dependency; casadi is only in the Docker base image of the race_stack); scikit-learn 1.3.2 (with 1.0.2 the baseline's GP node dies); writable /f110_utils folder for the Excel files of the GP node; import check through mpc_builder_loader; sector files of map f copied before the build"
image_size: 4.75 GB
build_minutes: 5
work_minutes: 155
date: "2026-12-28"
---

## Summary

FSDP runs in the simulator of the ForzaETH race_stack, in real time on two CPU cores, against an opponent at 53.8 % of the ego car's speed as in the paper. **FSDP completes 14 of 22 encounters (63.6 %); the paper reports 90.9 %. The success rate misses the tolerance that we fixed before the first run**, so the result is `partial`. The four other checks pass: length and duration of the manoeuvre are near the paper, and FSDP has a lower jerk, a lower steering rate and a shorter planning time than the Predictive Spliner.

The Predictive Spliner is also lower here than in the paper (59.1 % against 81.8 %). The difference between the two planners is one encounter in 22, too little to rank them. The kind of failure differs: in the judged sessions all 8 of FSDP's crashes are wall hits and all 9 of the baseline's are contacts with the opponent.

The prediction part agrees well with the paper: with a noisy opponent the error of the predicted path is 63 % lower than the baseline's (paper 64 %).

## Repository

- ROS 1 package `fsdp` for the `planner/` folder of the race_stack; Python nodes and a C++ extension (`mpc_builder`) for the QP. No Dockerfile, no scenario files, no evaluation script and no recorded data.
- Paper: DOI 10.1109/IROS60139.2025.11247679, arXiv 2503.06075.
- Branches `main` and `fsdp_test` (merged by pull request 2). One open issue, about hosting on Hugging Face; nothing about running the code.
- The README asks for `racecar_version:=SIM`. This car configuration was removed from the race_stack after commit a3d85ba (14 April 2025, branch `ros-noetic`), and the default branch is now ROS 2. We pin a3d85ba.

## Steps

1. Image from `ros:noetic-ros-base-focal`; the ROS apt source is changed to packages.ros.org because snapshots.ros.org answers 403.
2. race_stack a3d85ba with the simulator and the Predictive Spliner submodule, FSDP copied to `planner/fsdp`, `catkin build`.
3. Problems found and solved:
   - `osqp` and `casadi` are imported but not listed in `package.xml`, in the README or in `BUILD.md`. The Docker base image of the race_stack installs `casadi`; `osqp` is in none of its requirement files.
   - The README starts the planner with `headtohead.launch planner:=fsdp`. No public branch of the race_stack (checked on 28 December 2026) has a case for `fsdp` in this file, so only the controller starts. Our launch file includes `fsdp.launch` as well.
   - The README's check `import mpc_builder` fails, because the library stays in the source folder. The nodes load it with `mpc_builder_loader.py` and work.
   - `gaussian_process_opp_traj.py` writes Excel files to `/f110_utils/nodes/sgp_monitor/data` when the package `sgp_monitor` (not public) is missing. A user without root rights gets `PermissionError` and the node stops. The image has a writable folder at that place.
   - With scikit-learn 1.0.2 the GP node of the **baseline** dies (`ValueError: non-broadcastable output operand` in `frenet_converter.py`). It works with 1.3.2. FSDP is not affected: it uses scikit-learn's GP only to print a comparison.
4. Headless launch files (no RViz) with the README's settings. `docker/record.py` records the topics and `docker/evaluate.py` computes the metrics of the paper.

**Settings.** Map `f`, MAP controller, planner parameters as released. The ego car drives the race line at x0.8, the opponent at x0.43. These two factors are inferred: with 0.8, the opponent factors 0.43, 0.38 and 0.24 give all speed ratios of Fig. 5 (53.8, 47.5 and 30 %). Alone, the ego car follows x0.8 without touching the wall (laps of 16.2 s, largest lateral error 0.13 m).

**One encounter** ends with the first of: contact with the opponent (limits of the race_stack's own `collision_detector.py`), wall hit within 8 m of the opponent, or pass and return to the race line. The success rate is overtakes / (overtakes + crashes), as in the paper.

## Result

Two sessions of 11 encounters per planner, pooled.

| | Success | l [m] | T [s] | Jerk [m/s³] | Steering rate [rad/s] | Planner time [ms], mean / σ |
| --- | --- | --- | --- | --- | --- | --- |
| FSDP, here | **14 of 22, 63.6 %** | 21.22 | 3.93 | 6.54 | 0.37 | 2.90 / 9.97 |
| FSDP, paper (Tables II, IV) | 90.90 % | 22.67 | 4.85 | 42.72 | 0.40 | 10.43 / 31.33 |
| Predictive Spliner, here | 13 of 22, 59.1 % | 17.54 | 4.10 | 7.14 | 0.58 | 7.27 / 26.92 |
| Predictive Spliner, paper | 81.81 % | 23.15 | 5.23 | 93.64 | 0.50 | 40.17 / 33.81 |
| Spliner at 47.5 %, here (one session, not judged) | 6 of 11, 54.5 % | 17.59 | 3.88 | 7.04 | 0.54 | 0.74 / 2.15 |
| Spliner, paper | 72.72 % | 22.82 | 5.35 | 70.13 | 0.55 | 2.31 / 2.86 |

Criterion, written before the first run and not changed:

| Check | Result |
| --- | --- |
| C1 FSDP: at least 11 encounters, success at least 81.8 % | **missed** (63.6 %) |
| C2 FSDP: l and T within 25 % of the paper | passed (-6 %, -19 %) |
| C3 FSDP success not lower than the Predictive Spliner's | passed, by one encounter in 22 |
| C4 FSDP jerk and steering rate lower | passed (-8 % and -36 %; paper -54 % and -20 %) |
| C5 FSDP planner time at least 50 % lower | passed (-60 %; paper -74 %) |

- **Planner time.** The mean includes the cycles without an opponent in range, which take almost no time. Over the cycles above 0.5 ms it is 8.1 ms for FSDP and 44.4 ms for the Predictive Spliner, close to the paper's 10.4 and 40.2 ms. The paper does not say which cycles it counts.
- **Jerk.** Our values are 7 to 13 times lower than the paper's for both planners. The paper does not give the sampling or the source of the signal (we use the simulated speed, resampled at 40 Hz), so only the order of the two planners can be compared, and here the difference is small.
- **Wall hits of FSDP.** Four of the 8 are at s = 41 m, where the race line is 0.37 to 0.5 m from the right wall, just after a pass on the right; the others are behind the opponent, at 59 to 60 m and 76 m. The control messages had no longer gaps before these hits than at other times. The wall margins of FSDP are described in "Test of this branch" (an earlier version of this log gave 0.14 m, which was wrong). We did not test whether they are the cause.

**Prediction (Fig. 3 and 4).** Three runs with Gaussian noise on the detections (0.05 m, 0.1 m/s; our choice, the paper gives no level), both prediction nodes on the same detections, no overtaking:

| | FSDP | Baseline | Difference | Paper |
| --- | --- | --- | --- | --- |
| Error of the predicted path at lap 3, RMSE [m] | 0.0085 (0.0140, 0.0062, 0.0055) | 0.0228 (0.0242, 0.0239, 0.0204) | -63 % | 0.017 and 0.047, -64 % |
| Training, sparse GP and GP [s] | 0.165 | 2.54 | -94 % | -60.6 % |
| Prediction, sparse GP and GP [s] | 0.0060 | 0.0382 | -84 % | -83.9 % |

The times are printed by the FSDP node, which fits both models to the same data (7 fits per run). Two CPU cores are shared by all nodes, so the times are only indicative.

**All sessions.** Rates are achieved / nominal of simulator, controller and state machine; sessions below 0.8 of real time are not judged.

| Session | Overtakes / crashes | Rates | Use |
| --- | --- | --- | --- |
| FSDP 1 | 8 / 3 | 1.00, 1.01, 0.97 | judged |
| FSDP 2 | 6 / 5 | 1.00, 1.01, 0.97 | judged |
| Predictive Spliner 1 | 6 / 5 | 1.00, 1.00, 0.97 | judged |
| Predictive Spliner 2 | 7 / 4 | 1.00, 1.00, 0.98 | judged |
| Spliner, opponent x0.38 | 6 / 5 | 1.00, 1.00, 1.00 | reported only |
| FSDP, CPU quota instead of pinned cores | 0 / 2 | 0.80, 1.08, 0.76 | too slow, not judged |
| FSDP, clock at half speed | 4 / 7 | 1.00, 1.02, 0.99 of a clock at 0.5 x real time | not real time, not judged |
| FSDP, 100 s test of the pinned cores | 0 / 2 | 1.00, 1.04, 0.98 | test, not judged |
| FSDP, slower ego car (x0.65, opponent x0.35) | 7 / 4 | 1.00, 1.00, 0.98 | made afterwards, not judged |

The sessions that are not judged are not better than the judged ones, so leaving them out does not lower the result. Four more sessions gave no result: one FSDP session stopped at the `PermissionError` above (one overtake until then), one FSDP session with the slow clock and a CPU quota was stopped after one crash, one Predictive Spliner session had lost its GP node (scikit-learn 1.0.2), and one was stopped at its start to change to real time.

**Corrections to our own evaluation.** The first FSDP session showed that one wall hit was counted many times; since then a new encounter starts only 3 s after the last contact. This was before any judged session. The half-speed clock was our first remedy for the slow rates; pinned cores made it unnecessary.

**Final test** of the image as built, default command as normal user, with `EVENTS=2` to shorten it. It shows only that the command works: two encounters are fewer than C1 asks for, and without an overtake of the baseline C3 to C5 cannot be computed.

```
planner                     ok/crash    R %    l m    T s    jerk  steer  time ms
fsdp                ours         2/0 100.00  27.03   4.78    5.18   0.31     1.76
fsdp                paper             90.90  22.67   4.85   42.72   0.40    10.43
  rates (achieved/nominal): [{'odom': 1.0, 'drive': 1.0, 'state': 0.99}] pose resets: 0
predictive_spliner  ours         0/2   0.00      -      -       -      -     9.27
predictive_spliner  paper             81.81  23.15   5.23   93.64   0.50    40.17
  rates (achieved/nominal): [{'odom': 1.0, 'drive': 1.0, 'state': 0.98}] pose resets: 0
[demo] FAIL C1 success rate >= 81.8 %, >= 11 events
[demo] ok   C2 l and T within 25 % of the paper
[demo] FAIL C3-C5 baseline available
[demo] RESULT: FAIL
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ZJU-DDRX__FSDP.git
cd ZJU-DDRX__FSDP
docker build -t osrr/zju-ddrx__fsdp:demo .
docker run --rm --cpuset-cpus=1,3 osrr/zju-ddrx__fsdp:demo                  # one session per planner, about 20 minutes
mkdir -p out && chmod 777 out
docker run --rm --cpuset-cpus=1,3 -v $PWD/out:/out -e OUT_DIR=/out -e SESSIONS=2 osrr/zju-ddrx__fsdp:demo    # our table
docker run --rm --cpuset-cpus=1,3 -v $PWD/out:/out osrr/zju-ddrx__fsdp:demo \
    /ws/src/race_stack/planner/fsdp/docker/prediction.sh /out               # Fig. 3 and 4
```

The Spliner row: `-e PLANNERS=spliner:0.38`. Expected end of the default command: `[demo] RESULT: FAIL`, because of the success rate; single sessions vary (8 and 6 of 11 here).

## Limitations / notes

- The largest uncertainty is the speed of the ego car. The paper says "maximum trackable reference speed" and gives only the ratio. With a slower ego car (x0.65, opponent x0.35, one session, made after the judged ones) the success rate is the same, 7 of 11, and all 4 crashes are again wall hits.
- CPU 1 must be among the pinned cores, because `launch/fsdp.launch` pins the GP node to it.
- With 22 encounters the 95 % interval of FSDP's success rate is about 43 to 80 %. The paper's value fits 10 of 11 encounters; it does not give the number.
- Frenet and GBO (paper: 30 %) were not run. The tests on the physical car (Table III) cannot be repeated.
- `collision_prediction.py` calls `rate.sleep()` outside its main loop and uses a complete CPU core. The Predictive Spliner has the same code.
- In the sessions that were not judged, FSDP also touched the opponent (5 times in 5 sessions).
- Questions for the authors: which speed factor did the ego car have? Which map sections allowed overtaking? How many encounters are behind Table II, and how is the jerk computed?

## Reviewer note (2026-12-28)

- The encounters of the five stored sessions were counted again from the recordings with a separate script: FSDP 8 + 6 of 22, Predictive Spliner 6 + 7 of 22, Spliner 6 of 11, as above. The planner times agree too (2.90 and 7.27 ms; 8.07 and 44.36 ms over the cycles above 0.5 ms).
- Of the 8 wall hits of FSDP, 4 happen before the pass and 4 after it (at s = 41 m, 3.2 to 3.6 m in front of the opponent, before the return to the race line). No encounter of FSDP ends with a contact. If an encounter ended with the pass itself, FSDP would have 18 of 22 (81.8 %) and the Predictive Spliner still 13 of 22 (59.1 %). The paper does not say where an overtake ends. This was found after the runs and does not change the result.
- `partial` stays: C1 of the preset criterion is missed.

## Test of this branch (2026-12-28)

Same computer as the replication, two pinned CPU cores, real time. The plan (settings, number of sessions, rules) was written before the first of these runs. `docker/record.py` now also stores the planned path; the evaluation and the pass criterion are unchanged. All sessions had rates of at least 0.94 of the nominal ones.

**Repetition with the released settings.** Two more sessions per planner, pooled with the four sessions above:

| 44 encounters per planner | Success | 95 % interval | Crashes | l [m] | T [s] | Jerk [m/s³] | Steering rate [rad/s] | Planner time [ms], all cycles / cycles above 0.5 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FSDP (8, 6, 9, 7 of 11) | **30 of 44, 68.2 %** | 53 to 80 % | 14 wall hits, no contact | 22.26 | 4.05 | 5.71 | 0.37 | 2.81 / 8.65 |
| Predictive Spliner (6, 7, 6, 7 of 11) | 26 of 44, 59.1 % | 44 to 72 % | 18 contacts, no wall hit | 17.20 | 4.00 | 6.75 | 0.58 | 7.27 / 50.2 |

C1 is missed again, C2 to C5 pass. The difference between the planners can be chance (Fisher's exact test, p = 0.51). The wall hits of FSDP are at three places: s = 41 m (7, all after the pass), 59 to 60 m (3) and 76 m (4). If an encounter ended with the pass itself, FSDP would have 37 of 44 (84.1 %) and the Predictive Spliner still 26 of 44; this way of counting was found after the first runs and is not used for the result.

In these four sessions no encounter of FSDP ended with a contact (but see the final test). After some of the wall hits, the simulated opponent, which does not react, ran through the stopped car about 1.5 s later (7 signals of the race_stack's detector in the four sessions); these are not counted.

**Two variants of FSDP**, two sessions each:

| 22 encounters each | Success | Against the released settings | l [m] | T [s] | Jerk | Steering rate | Planner time, all / above 0.5 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OSQP as the solver of the MPC | **21 of 22, 95.5 %** (10 and 11 of 11) | p = 0.013 | 20.16 | 3.90 | 8.19 | 0.57 | 3.00 / 10.7 |
| Controller parameters of the simulated car (`headtohead.launch racecar_version:=SIM`) | 12 of 22, 54.5 % (8 and 4 of 11) | no difference shown | | | | | |

- `solve_qp` in `src/mpc/mpc_tracking_controller_ca.py` has two solvers, `"ptc"` (the default, 200 fixed iterations) and `"osqp"`. The paper cites OSQP, but for the fit of the initial trajectory (Eq. 9); it does not name the solver of the MPC.
- With OSQP the success rate is that of the paper, but C4 fails: the steering rate is as high as the baseline's (0.57 and 0.58) and the jerk is higher (8.19 and 6.75). So neither solver gives all results of the paper at the same time.
- OSQP needs one more change: `m.setup` raises a `ValueError` when a lower limit is above the upper limit, which would stop the node. `docker/solver_osqp.patch` returns "no solution" in this case. This happened often (127 and 114 times in the two sessions).
- **Why the solver matters.** We stored 104 problems of the MPC in one more session (150 s, not counted) and solved them with both. OSQP finds no solution for 76 of them; for 48 the lower limit is above the upper one. In the other 28, OSQP keeps the limits within 1 cm, and the PTC solution exceeds them in all 28, by 0.75 m in the median, and stays close to the reference path. So PTC publishes paths where the limits cannot be kept, and OSQP waits for a better place: 21 of its 21 passes are between s = 27 and 35 m.
- These are the limits of the MPC, which also hold the car on one side of the opponent. Measured against the walls alone (with the margin of the MPC), the PTC path is
  too close in 12 of the 28 problems (at most 0.21 m) and the OSQP path in 20 of 28 (at most 0.74 m). So the paths of OSQP are not safer in themselves. The gain
  probably comes from the cycles without a solution, in which the planner waits; we did not test this separately.
- **Wall hits.** In all 6 wall hits of the two new sessions, and in the 4 of the final test, the car followed the last planned path within 6 cm, and this path itself had only 0.11 to 0.21 m between the centre of the car and the wall. The same holds for the 10 wall hits with the controller of the simulated car (0.13 to 0.19 m). The limits of the MPC ask for about 0.33 m (`0.5 * width_car + half_width + margin`), but PTC does not enforce them, and the two other checks (`gen_raw_traj_cpp`, `check_fit_traj_valid`) ask for 0.10 m (`safe_dist`). The parameter `spline_bound_mindist` (0.20 m) is used only to choose the side (`_more_space`), not to limit the path. We did not test a larger `safe_dist`.

**Installation, checked once more**

- `headtohead.launch perception:=False planner:=fsdp` starts only `controller_manager` and `l1_param_tuner`; with `planner:=predictive_spliner` it starts 12 nodes.
- `import mpc_builder` fails after `catkin build` and `source devel/setup.bash`.
- Without a writable `/f110_utils` the GP node of FSDP stops at the first Excel file.
- With scikit-learn 1.0.2 the GP node of the Predictive Spliner stops with the same `ValueError` as before.

The variant with OSQP: add `-e SOLVER=osqp -e PLANNERS=fsdp:0.43 -e SESSIONS=2` to the `docker run` command.

**Final test**, from a fresh clone of this branch, default command (20 minutes, load of the computer 10 to 13, rates at least 0.98):

```
planner                     ok/crash    R %    l m    T s    jerk  steer  time ms
fsdp                ours         6/5  54.55  19.68   4.20    8.38   0.45     2.59
fsdp                paper             90.90  22.67   4.85   42.72   0.40    10.43
  crashes: 1 contacts with the opponent, 4 wall hits, 3 of them after the pass
predictive_spliner  ours         7/4  63.64  18.62   4.43    8.76   0.53     7.41
predictive_spliner  paper             81.81  23.15   5.23   93.64   0.50    40.17
  crashes: 4 contacts with the opponent, 0 wall hits, 0 of them after the pass
[demo] FAIL C1 success rate >= 81.8 %, >= 11 events
[demo] ok   C2 l and T within 25 % of the paper
[demo] FAIL C3 success rate >= Pred. Spliner
[demo] ok   C4 jerk and steering rate < Pred. Spliner
[demo] ok   C5 planner time at least 50 % lower
[demo] RESULT: FAIL
```

- This session has the first contact of FSDP in a judged session: at s = 22.6 m the car stopped an overtake that it had just begun and touched the opponent from behind.
- **All five sessions together** (55 encounters per planner): FSDP 36, 65.5 % (95 % interval 52 to 77 %), with 18 wall hits and 1 contact; Predictive Spliner 33, 60.0 % (47 to 72 %), with 22 contacts. FSDP: l 21.83 m, T 4.08 s, jerk 6.16 m/s³, steering rate 0.38 rad/s, planner time 2.77 ms (8.3 ms above 0.5 ms). Predictive Spliner: 17.50 m, 4.09 s, 7.18, 0.57, 7.30 ms (51.2 ms). With the pass as the end of an encounter: 46 of 55 (83.6 %) and 33 of 55.
- A short test of `-e SOLVER=osqp -e PLANNERS=fsdp:0.43 -e EVENTS=2`: the command works; one overtake and one wall hit, at s = 58 m in the first encounter, the same place and moment as the only crash of the two sessions above. With this test OSQP has 22 of 24 encounters (91.7 %).
