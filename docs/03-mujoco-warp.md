# 3. MuJoCo Warp

[← CPU MuJoCo](02-cpu-mujoco.md) · [Guide](../README.md) · [Next: Policy inference →](04-policy-inference.md)

MuJoCo Warp runs MuJoCo on the GPU. It's built for many independent worlds (RL training), but it also steps one
big scene. The settings that are fast in one case are slow in the other, so most of this chapter is about
choosing them.

## Solver choice depends on world size

One world of 256 robots, physics ms per control step:

| | CPU Newton | Warp Newton | Warp CG |
|---|---|---|---|
| 256 Go1 | 27.3 | **127** (5× slower than CPU) | **6.26** (4× faster than CPU) |
| 64 G1 | 9.0 | 21.5 | 2.03 |

Newton factorises a dense nv × nv matrix per world. With 256 robots in one world nv is in the thousands and
that's cubic. CG only needs matrix-vector products.

Now the same 1,024 humanoids split into worlds of different sizes (RTF):

| Robots per world | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| **Newton × 10** | **2.82** | 1.70 | 1.05 | 0.57 | 0.25 |
| CG × 30 | 1.13 | 1.27 | **1.28** | 1.27 | 1.18 |

![Solver by world size](../figures/solver_worldsize.png)

**Newton for small worlds (up to ~6 robots), CG for anything bigger.** For batched RL training (one robot per
world), Newton beat CG by ~3× in throughput. Newton converges in a few iterations: 5 instead of 10 gave the same
fidelity and 3% more speed.

## Iterations: enough, not more

Too few CG iterations doesn't just lose accuracy, it blows the scene up:

| Scene | CG iterations | Result |
|---|---|---|
| 256 SONIC humanoids, one world | 15 | 1.48× real time, then **150 of 256 fall**, joint error 5e4 rad (exploded) |
| | 30 | stable |
| 1,024 NablaMimic, 32 per world | 30 → 25 → 20 | 1.18× → 1.33× → **1.54×**, same error and falls |
| 1,024 SONIC, 32 per world | 20 | falls +30% vs 30 |
| 512 SONIC, 32 per world, robots touching | 30 → 50 | falls 14.6% → **10.2%**, matching CPU MuJoCo exactly |

The right count depends on the policy as well as the scene: NablaMimic, trained in MuJoCo Warp, is happy at 20;
SONIC needs 50 when robots pile into each other. Without robot-robot contact the solver made no difference to
SONIC at all (CG = Newton, 7–8% falls). **Tune iterations on the hardest scene you'll run (a pile-up), and check
falls, not just speed.**

![SONIC falls by solver and world size](../figures/sonic_falls_solver.png)

## Contact and constraint buffers

MuJoCo Warp preallocates contact and constraint capacity per world. Too small and contacts are dropped silently,
bodies interpenetrate and the scene explodes; too large and you pay in GPU memory and speed.

- **Size for the worst moment, not the average.** Mixed crowds peaked at ~9 contacts per robot, but robots
  stepping in sync put their feet down together (overflowed 24 per robot), and a fallen humanoid touches the floor
  with every capsule. We use 40 contacts per robot for synced crowds, 48 for one-world G1 crowds, and at least 64
  per world.
- **Constraint rows**: our first budget (`4 × contacts + nv`) overflowed when a robot fell in a one-robot world;
  `4 × max(contacts, 64) + nv + njnt` (joint limits count too) fixed it.
- **Check for overflow** every ~50 steps from the host (contact count vs capacity). A crowd whose contacts grow
  faster than robots fall will overflow and explode a few seconds later.
- **Oversized buffers cost real speed.** Upstream NablaMimic's evaluation buffers (~1,000 contacts per world for 502
  possible pairs) vs its training buffers (64 contacts, 192 rows): **1.6× slower at 1,024 robots**, and out of GPU
  memory at 4,096 (see [Engines compared](06-engines-compared.md)).

## The quadratic memory wall

`mujoco_warp.put_model` builds arrays over **all ngeom² / 2 geom pairs** on the host before filtering them. One
world's peak host RAM therefore grows with the square of the robots in it:

| G1s in one world | 128 | 256 | 384 | 512 |
|---|---|---|---|---|
| peak host RAM | 1.8 GB | 4.4 GB | 8.8 GB | ~14.6 GB (OOM on 16 GB) |
| GPU memory | 0.6 GB | 1.5 GB | 3.0 GB | ~5 GB |

The transient peak (3.2 GB at 256) settles to 0.5 GB after upload, but the peak is what kills you. On a 16 GB
machine the ceiling is **~400 humanoids per world**. The GPU isn't the limit. Deleting non-colliding geoms (see
[CPU MuJoCo](02-cpu-mujoco.md#collision-level-of-detail-the-best-trick-we-found)) halves ngeom and helps; sharding
removes the wall.

## Shard the scene into many worlds

Put n robots into K worlds of n/K robots each, stepped together in one CUDA graph (`nworld = K`). `put_model`
only ever sees n/K robots, so memory is set by world size, not crowd size. And it's **faster even when memory is
fine**: each world's broadphase and constraint problem shrinks.

| 1,024 NablaMimic humanoids | 4 × 256 | 8 × 128 | 16 × 64 | **32 × 32** |
|---|---|---|---|---|
| RTF | 0.63 | 0.77 | 0.83 | **0.87** |
| peak host RAM | 3.3 GB | 1.5 GB | 1.0 GB | 1.0 GB |
| peak GPU memory | 1.6 GB | 0.7 GB | 0.5 GB | 0.4 GB |

256 robots in 2 worlds of 128 already beat one world of 256 by 33%. Fidelity held at every world size (0.058–0.064
rad joint error).

![World-size sweep at 1,024 robots](../figures/nabla_worldsize_1024.png)

**Don't build the n-robot model just to keep track of it.** We first built a full n-robot `MjModel` on the host
for bookkeeping (indices, resets). Its build time grows superlinearly: 73 s at 256 robots, 336 s at 1,024,
**1,229 s at 2,048**. Building only the per-world model and addressing robot *i* as (world, local index) brought
setup to **12 s at any size** (measured up to 8,192 robots).

![Setup time by crowd size](../figures/setup_time.png)

## Re-tiling: sharding without losing contacts

Robots in different worlds can't touch. How much does that lose? In one undivided 256-humanoid crowd we logged
every robot-robot contact over 30 s: **195 of 256 robots touched someone**. Then we replayed those contacts against
different partitions:

| Robots per world | fixed row bands | square tiles | re-tiled every 5 s | **re-tiled every 1 s** |
|---|---|---|---|---|
| 64 | 13.7% lost | 15.7% | 6.1% | **2.2%** |
| 32 | 30.5% | 22.2% | 10.3% | **3.5%** |
| 16 | 66.0% | 29.8% | 13.6% | **5.8%** |

Re-tiling: every second, sort robots into square tiles by their current xy position, then move every robot's
state (qpos, qvel, ctrl, solver warm start, and the policy's own history) to its new slot in one GPU gather, and
recompute kinematics. Live, it kept **81–92% of contacts at 2.1× the one-world speed**, and cost nothing measurable.

![Robot-robot contact kept by partition](../figures/retile_contacts.png)

## One robot per world

When robots don't need to touch each other (training, evaluation, spread-out crowds), go all the way: n worlds
of 1 robot, Newton solver. It's the fastest MuJoCo Warp configuration we found:

| | Robots | RTF |
|---|---|---|
| NablaMimic humanoids | 1,024 | 2.82× (3.96× with bf16 policy + 2 × 10 ms steps) |
| G1 velocity policy | 4,096 | **1.08×** (32 per world, CG: 0.37×) |
| Go1 velocity policy | 4,096 | 2.14× |
| Go1 velocity policy | 16,384 | 0.58×, none fell |
| SONIC humanoids | 1,024 | 1.70× |

## Timestep and substeps

NablaMimic was trained with 4 × 5 ms physics substeps per 20 ms control step. Running 2 × 10 ms instead:

| 1,024 humanoids | RTF | Joint error | Terminated |
|---|---|---|---|
| Newton, 1 per world, 4 × 5 ms (bf16 policy) | 3.16× | 0.056 | 52 |
| Newton, 1 per world, 2 × 10 ms | **3.96×** | 0.058 | 53 |
| CG × 30, 32 per world, 4 × 5 ms | 1.18× | 0.059 | 61–69 |
| CG × 30, 32 per world, 2 × 10 ms | 2.10× | 0.064 | 79 |

Nearly 2× faster. Newton keeps fidelity; CG loses some. It's outside the policy's training distribution, so
measure falls before you adopt it.

## CUDA graphs

Capture the physics substeps of one control step as one CUDA graph and replay it: that's the baseline for
everything above. Capturing the PyTorch observation/policy code too added only 1–3%: once physics is a single graph,
the remaining ~20 small kernels per step barely matter.

## Version pinning

`warp-lang` 1.18+ needs a CUDA 13 driver. On a 12.x driver, pin `warp-lang==1.17.0` with MuJoCo Warp 4.0.1.

[Next: Policy inference →](04-policy-inference.md)
