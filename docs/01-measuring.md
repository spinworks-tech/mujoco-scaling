# 1. Measuring

[← Guide](../README.md) · [Next: CPU MuJoCo →](02-cpu-mujoco.md)

Most "N× faster" claims for simulators break down in one of three ways: the baseline was weak, the fast version
quietly does less work, or the machine was busy with something else. This chapter is how we avoided all three.

## The baseline: the standard setup

Every number in this guide is compared with what most people run first:

- one MuJoCo `MjData` holding every robot (so they can collide), stepped with CPU `mj_step`, Newton solver;
- one **batched** policy forward per control step: all N observations in one `(N, obs_dim)` matrix, one ONNX
  Runtime call. Batching already beats one call per robot by a wide margin, so it belongs in the baseline.

At 256 G1 humanoids this baseline runs at 0.25× real time with a 0.2M-parameter MLP, and at 0.17× with the
9M-parameter NablaMimic tracker. At 1,024 NablaMimic humanoids it is 0.03×: 396 ms of policy and 293 ms of physics
for every 20 ms control step.

## Report speed and fidelity together

| Metric | What it is | Why |
|---|---|---|
| **RTF** | simulated time ÷ wall time | the headline; 1.0× = real time |
| physics ms, policy ms | per control step, each measured alone | tells you which part to attack next |
| **falls** | base tilted > 60°, or the policy's own termination test | catches broken physics and broken policies |
| **tracking error** | mean joint error vs the reference motion (rad), or achieved vs commanded speed | catches "stable but wrong" |
| contacts | `ncon`, robot-robot pairs | contacts, not robot count, drive cost in crowds |
| peak RAM / GPU | cgroup memory, `nvidia-smi` | the limit you hit before compute |

A speed-up only counts if falls and tracking match the reference. Two examples of why "it didn't fall" is not
enough:

- Rounding a Go1's observations too coarsely kept every robot upright, but they covered **7.3 m in 10 s instead of 5.1 m**
  (43% too fast):
  the velocity feedback rounded to zero and the policy kept pushing.
- A crowd simulation can "succeed" because the physics engine reset itself halfway through (see
  [Pitfalls](07-pitfalls.md)).

## Negative controls: prove the good result isn't luck

When you port a policy (observation layout, joint order, action scaling), low tracking error only means something
if a broken port produces high error. For every port we ran deliberate mistakes:

| Policy | Broken on purpose | Result |
|---|---|---|
| SONIC | joint order left as identity | 0.88 rad error, **falls at 0.42 s** (correct port: 0.06–0.11 rad, no falls) |
| NablaMimic | anchor rotation as rows instead of columns | falls at 3.3 s |
| NablaMimic | velocity scales 1 instead of 0.2 / 0.5 | falls at 1.3 s |
| NablaMimic | legs swapped in the reference | 0.072 rad, no fall: a weak control (a mirrored gait is still a gait) |

If a control doesn't fail, it doesn't test anything: note it and pick a stronger one.

## Lockstep tests for every optimisation

Each optimised path got one test that runs it in lockstep with the slow path and compares outputs:

- GPU loop vs host loop, 100 steps: actions within 5e-7, identical controls, same terminations.
- Sharded worlds vs one world after reset: state, rotation matrices to 1e-12, observations, control limits.
- Re-partitioning robots between worlds: each robot's observation after a random permutation equals the one
  before, exactly.

On MuJoCo Warp two identical runs already differ (contact order is nondeterministic), so compare against the
run-to-run spread, not against zero: 2 worlds vs 1 world differed by 1.4e-2 in qpos, the same as two 1-world runs.

## A benchmark harness that can't take the machine down

A 512-humanoid MuJoCo Warp setup was killed by the OOM killer, and a second attempt took the whole machine
down (see [MuJoCo Warp: memory](03-mujoco-warp.md#the-quadratic-memory-wall)). Since then every job runs inside a wrapper that:

- puts the job in a **cgroup with a hard RAM cap and no swap** (`systemd-run --user --scope
  -p MemoryMax=11G -p MemorySwapMax=0`), so the kernel kills the job, never the desktop;
- reads memory from the cgroup's `MemoryCurrent`, not a process tree (a `ps` tree showed 0.66 GB while 4.5 GB
  was in use) and, as a watchdog, kills the **whole scope**, not just the launcher PID (python kept running);
- logs RAM, swap and GPU memory every 5 s and prints one summary line with the peaks;
- waits for a quiet machine (low load, free RAM, nothing on the GPU) before starting, and reports the peak load
  during the run, so a timing taken while something else compiled is flagged, not trusted;
- holds a lock, so two benchmark queues never overlap, and wraps every run in `timeout`.

That last part matters: one benchmark once ran for 15 h 46 min because MuJoCo had reset a diverged simulation
and the loop's `while time < duration` never ended.

## Profile each part alone

For GPU work, time each piece in isolation with `torch.cuda.synchronize()` around it. A 1,024-humanoid step,
profiled this way:

| Part | CG × 30, 32 robots per world | Newton × 10, 1 robot per world |
|---|---|---|
| physics (4 substeps, one CUDA graph) | 14.08 ms (81%) | 4.13 ms (57%) |
| observations | 0.26 | 0.26 |
| policy fp32 / fp16 / bf16 | 1.80 / 1.58 / 1.39 | 1.81 / 1.37 / 1.25 |
| history, termination, error | 0.89 | 0.86 |
| **full step** | **17.28** | **7.30** |

The profile decides what's worth doing next. Here, any policy trick can win at most 25% in the right column and
10% in the left.

[Next: CPU MuJoCo →](02-cpu-mujoco.md)
