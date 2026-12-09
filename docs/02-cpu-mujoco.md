# 2. CPU MuJoCo

[← Measuring](01-measuring.md) · [Guide](../README.md) · [Next: MuJoCo Warp →](03-mujoco-warp.md)

Before reaching for a GPU, get the CPU path right. Several of these wins carry over unchanged to MuJoCo Warp.

## Where the time goes

All robots in one `MjData`, CPU `mj_step`, policy batched. Per control step (Go1: 4 × 5 ms, G1: 2 × 5 ms):

| Robots | Go1 physics | Go1 policy | Go1 RTF | G1 physics | G1 policy | G1 RTF |
|---|---|---|---|---|---|---|
| 1 | 0.12 ms | 0.13 ms | 81× | 0.18 ms | 0.16 ms | 29× |
| 16 | 1.44 | 0.27 | 11.6× | 2.3 | 0.42 | 3.7× |
| 64 | 6.0 | 0.69 | 3.0× | 9.0 | 0.75 | 1.03× |
| 256 | 27.3 | 1.45 | 0.70× | 38.3 | 1.55 | 0.25× |

- **Physics is ≥ 90% of the step from 16 robots up**, roughly linear: ~0.1 ms per Go1 and ~0.15 ms per G1. One
  core holds real time for about 180 Go1s or 64 G1s.
- With a small MLP policy, nothing you do to the policy can save more than ~5%.
- **Contacts, not robot count, set the cost.** 16 Go1s converging on one point went from 2.5 to 7 ms of physics
  per step with no falls.

## Collision level of detail: the best trick we found

Legged-robot models ship with a collision capsule on every limb segment. In a crowd that means arms and shins
tangling with neighbours: work for the solver, and situations the policy never saw in training. We keep only
**feet plus torso/trunk/head** as colliders (robots still bump body to body):

| Scene | Physics ms, full → lite | Falls, full → lite |
|---|---|---|
| 64 Go1, CPU | 6.63 → 5.23 (−21%) | 0 → 0 |
| 256 Go1, CPU | 32.3 → 23.4 (**−28%**) | 1 → 0 |
| 64 G1, CPU | 9.57 → 7.84 (−18%) | 0 → 0 |
| 256 G1, CPU | 42.2 → 32.8 (−22%) | **22 → 1** |
| 256 G1, MuJoCo Warp CG × 30 | 11.8 → 8.9 (−24%) | 29 → 2 |

Cheaper **and** more stable. Two details that matter:

- **Delete the non-colliding geoms; don't just set `contype = conaffinity = 0`.** With explicit inertia the
  trajectories are bit-identical, and the geom count halves for the G1 (298 → 154 for 9 robots) and drops 5× for
  the Go1 (271 → 55). Disabled geoms still cost memory and broadphase setup, which is what limits MuJoCo Warp (next
  chapter).
- **Headless runs don't need visual meshes.** Duplicated per robot, they ran a 256-Go1 build out of memory. Render
  offline from recorded states instead: one visual robot model stamped N times per frame with `mjv_addGeoms` takes
  seconds; building 256 G1s with their own meshes took over 10 minutes.

## The thread pool the Python bindings don't expose

`libmujoco` exports `mju_threadpool(mjData*, nthread)`; the Python bindings don't wrap it, but one `ctypes` call
attaches a pool to your `MjData`. MuJoCo then solves each constraint island (a robot not touching anyone is its
own island) in parallel.

```python
import ctypes, glob, os, mujoco

def threadpool(d: mujoco.MjData, nthread: int):
    lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco*.so*"))[0])
    lib.mju_threadpool.argtypes, lib.mju_threadpool.restype = [ctypes.c_void_p, ctypes.c_int], None
    lib.mju_threadpool(ctypes.c_void_p(d._address), nthread)
    assert d.threadpool != 0
```

(Tested with MuJoCo 4.0.1 on Linux; check the symbol exists in your build.)

| Threads | 64 Go1 physics | 64 G1 physics |
|---|---|---|
| 1 | 6.23 ms | 9.28 ms |
| 2 | 5.21 (−16%) | 6.79 (−27%) |
| 4 | 5.30 | 6.56 (−29%) |

It saturates at 2 threads because only the constraint solver is parallel; kinematics and collision stay serial.
It's free, so turn it on. Once the policy moves to the GPU and the cores are idle it's worth more: −27 to −30% of
physics for SONIC crowds of 64–512.

## ONNX Runtime will steal your physics cores

ONNX Runtime's intra-op threads **spin** between calls by default. On a 4-core machine they competed with
`mj_step` and made physics **2× slower**. Set `session_options.add_session_config_entry(
"session.intra_op.allow_spinning", "0")`.

The same contention kills CPU-side pipelining: running physics in one thread while ONNX Runtime computes the next
action in others slowed **every** component by ~40% (encoder 7.4 → 10.2 ms, physics 14.7 → 21.4 ms), so a
predicted 1.6× became +21–24%. Overlap on a saturated CPU buys little.

## CPU or GPU? The crossover

MuJoCo Warp costs about 3 ms per control step even for a handful of robots (kernel launches), then grows slowly.
The CPU starts near zero and grows linearly.

![CPU vs GPU physics crossover](../figures/velocity_crossover.png)

| Robots | Go1 CPU | Go1 Warp | G1 CPU | G1 Warp |
|---|---|---|---|---|
| 16 | **1.46 ms** | 2.61 | **2.22** | 2.92 |
| 24 | **2.42** | 3.16 | 3.28 | **3.25** |
| 32 | 3.29 | **2.62** | 4.43 | **3.37** |
| 64 | 6.30 | **3.22** | 9.17 | **4.18** |

The crossover is around **28 Go1s / 24 G1s per scene**. Below that, CPU Newton; above, MuJoCo Warp.

## Sleeping never triggers under an active policy

MuJoCo 4 can put idle bodies to sleep. With a policy in the loop it never happened: 0 of 64 robots slept at any
tolerance (0.001 to 0.05), standing or walking, Go1 or G1. A policy keeps making tiny corrections (a "standing"
G1 drifts at 0.001 m/s), so no robot stays quiet long enough. To use sleep, gate the policy off for idle robots
and hold their last control.

## Ray casts: the hidden quadratic

A rough-terrain Go1 policy reads a 17 × 11 height scan: 187 rays per robot per step. On the CPU, one `mj_ray` per
ray:

| Robots | Rays per step | CPU scan | CPU µs/ray | Warp scan | Warp µs/ray |
|---|---|---|---|---|---|
| 16 | 2,992 | 9.7 ms | 3.2 | 0.5 ms | 0.17 |
| 64 | 11,968 | 85 ms | 7.1 | 2.6 ms | 0.22 |
| 256 | 47,872 | 1,095 ms | 23 | 44.5 ms | 0.93 |

Each ray tests every geom in the scene, so the cost per ray grows with the robot count and the total with its
square: at 256 robots the scan is **44× the robots' own physics**. Batch all rays of the crowd into one MuJoCo Warp
`rays` call (20–33× cheaper), and beyond a few hundred robots per world restrict each ray to the floor and nearby
geoms, or shard the scene.

## Batched simulation for training: `rollout` on the CPU

For many independent environments (RL training), `mujoco.rollout` steps them in native threads:

| Go1, robot-steps per second | |
|---|---|
| Python loop over `mj_step` (64 envs) | 8.3k |
| `rollout`, 1 / 2 / 4 threads (256 envs) | 9.4k / 16.6k / 24.1k |
| MuJoCo Warp, 4,096 worlds | **493k** |

`rollout` scales 2.6× on 4 threads; a GPU is 18–26× faster still (see [Scaling](05-scaling.md#batched-rl-throughput)).

## Compiling MuJoCo for your CPU: don't bother

The pip wheel targets plain AVX (no AVX2, no FMA). We rebuilt MuJoCo 4.0.1 from the same source with gcc 13 for a
4-core AVX2 + FMA desktop CPU, three ways, and ran the same benchmarks interleaved, twice each:

| Build | G1 `rollout`, 4 threads | 64 G1s in one scene, physics per control step | Same trajectory as the wheel? |
|---|---|---|---|
| **pip wheel** | **17.5k robot-steps/s** | **10.83 ms** | – |
| gcc, MuJoCo's default flags | 16.5k (−6%) | 12.17 ms | bit for bit |
| gcc, `-march=native` | 16.6k (−5%) | 12.33 ms | bit for bit |
| gcc, `-march=native -ffp-contract=fast` | 16.8k (−4%) | 12.20 ms | no, differs from the first step |

![MuJoCo builds compared](../figures/mujoco_builds.png)

- **`-march=native` doesn't change the physics at all.** MuJoCo compiles its C engine as strict C11, and gcc never
  fuses multiply-adds in ISO C mode; the FMA instructions it did emit are all in the C++ model compiler. The hot
  loops (`mju_dot`, the Cholesky solves) are hand-written AVX intrinsics, identical in every build.
- **Forcing FMA buys 1–2%** and changes every trajectory, so recorded results stop reproducing bit for bit.
- **The compiler matters more than the instruction set**: every gcc build was 4–21% slower than the wheel (which
  is built with clang). The CPU step is not limited by floating-point width, so the 18–26× GPU lead for batched
  training is a data-layout gap, not an instruction gap.

If you do rebuild, see the [libc++ pitfall](07-pitfalls.md#a-self-built-libmujoco-crashes-in-mjspec).

## Which CPU to rent: count real cores

The same G1 `rollout` benchmark (256 environments, physics + ONNX Runtime policy) on AWS spot instances, December 2026:

| Instance (8 vCPUs, ~$0.12–0.16/h spot) | CPU | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|
| Our desktop (4 cores) | Kaby Lake, AVX2 | 5.8k | 17.5k | – |
| c6i.2xlarge | Intel Ice Lake, 4 cores + SMT | 6.8k | 22.4k | 24.3k |
| c7i.2xlarge | Intel Sapphire Rapids, 4 cores + SMT | 7.3k | 23.7k | 29.0k |
| c8i.2xlarge | Intel Granite Rapids, 4 cores + SMT | **9.0k** | **30.7k** | 38.5k |
| c7a.2xlarge | AMD Zen 4, 8 cores | 8.3k | 29.4k | **51.8k** |
| c8g.2xlarge | Graviton4 (ARM), 8 cores | 6.5k | 22.2k | 38.8k |

![G1 rollout throughput by CPU](../figures/isa_throughput.png)

- **An Intel 8-vCPU instance is 4 cores with hyperthreading; AMD and ARM give you 8 real cores.** Per core,
  Granite Rapids is fastest (1.75× our desktop); per rented dollar, Zen 4 wins.
- **A big CPU doesn't catch a mid-range GPU.** 16 Sapphire Rapids cores (c7i.8xlarge) reach 76k robot-steps/s,
  9× one core; hyperthreads add ≤ 3% more. That's 1/6 of an RTX 4060 Ti on MuJoCo Warp (454k): matching it would
  take ~96 cores, about $8.6/h on demand.
- **MJX on JAX's CPU backend is not an alternative**: 0.4–1.2k robot-steps/s on the same chips, 20–60× below
  threaded `rollout`.
- **One big scene doesn't get faster with cores**: a 64-humanoid crowd in one `mj_step` runs at 1.0–1.4× real time on
  every instance.
- Changing CPU vendor or thread count changes trajectories: see [Determinism across CPUs](06-engines-compared.md#determinism-across-cpus).

[Next: MuJoCo Warp →](03-mujoco-warp.md)
