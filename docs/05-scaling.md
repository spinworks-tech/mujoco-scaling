# 5. Scaling to thousands

[← Policy inference](04-policy-inference.md) · [Guide](../README.md) · [Next: Engines compared →](06-engines-compared.md)

This chapter puts the previous three together: how a crowd of humanoids running a 9M-parameter motion tracker went
from 0.03× real time to 4.95×, and from a 400-robot ceiling to 16,384.

## The journey at 256 humanoids

![256 NablaMimic humanoids, each optimisation step](../figures/nabla_ladder_256.png)

| Step | What changed | RTF | Fidelity cost |
|---|---|---|---|
| Standard | CPU policy, CPU `mj_step`, one batched call | 0.17× | reference |
| GPU policy | 55 ms → ~1 ms per call | 0.34× | none (TF32 off) |
| + CPU thread pool | `mju_threadpool` with 4 threads | 0.46× | none |
| GPU physics, one world | MuJoCo Warp, CG × 30 | 1.03× | none |
| 2 worlds × 128 | sharding | 1.33× | none |
| 8 worlds × 32 | smaller worlds | 1.84× | robots meet only within their world |
| + GPU loop | obs, policy, physics on one stream | **2.31×** | none |
| + re-tiling every second | keeps 81–92% of contacts | 2.24× | none measurable |

**13.6× in total, with robots still able to touch each other.**

## The same journey for SONIC (22.5M parameters)

![256 SONIC humanoids, each optimisation step](../figures/sonic_ladder_256.png)

| 256 SONIC humanoids | RTF |
|---|---|
| Standard | 0.19× |
| GPU policy | 0.30× |
| + CPU thread pool | 0.42× |
| GPU physics, one world | 0.87× |
| 8 worlds × 32 | 1.44× |
| + GPU loop | **1.81×** |

Then at 1,024 with one robot per world: **1.70×**; at 4,096: 0.51×.

## Speed by crowd size

![NablaMimic crowds: speed by method and crowd size](../figures/nabla_scaling.png)

Every method slows down as the crowd grows, but the gap widens: at 1,024 humanoids the standard setup is at 0.03×
(396 ms of policy and 293 ms of physics per 20 ms step), while the GPU loop on 32-robot worlds is at **1.17×, 39×
faster**.

![Fastest setup by crowd size](../figures/best_by_size.png)

| Humanoids | Robot contact kept (CG × 30, 32 per world, re-tiled) | No contact (1 per world, Newton) | + bf16 policy + 2 × 10 ms steps |
|---|---|---|---|
| 256 | **2.24×** | – | – |
| 1,024 | 1.15× | 2.82× | **4.95×** (165× the standard setup) |
| 4,096 | 0.34× | – | – |
| 8,192 | – | 0.40× | – |
| 16,384 | 0.09× | 0.20× | **0.39×** |

Beyond ~2,000 robots the GPU is saturated and step time doubles with N. With contacts kept, the real-time point on this
card is ~1,200 humanoids.

<p align="center">
  <img src="../media/crowd_16k.webp" alt="Camera pulls back from one humanoid to 16,384 humanoids, each on its own motion clip" width="100%">
</p>

16,384 humanoids, one robot per world, bf16 policy, 2 × 10 ms steps: 0.38× real time, 3.2 GB of GPU memory in
this recording. ([Full-quality MP4](https://github.com/spinworks-tech/mujoco-scaling/releases/download/media-v1/crowd_16k_x.mp4).)

Fidelity was flat across every size: 0.054–0.064 rad joint error, 5–8% of robots (4.7% at 16,384) terminated by the policy's own
strict check (height or orientation off the reference), the same as the 256-robot reference.

## Memory: from a wall to a gigabyte

![Peak host RAM by crowd size and world size](../figures/nabla_memory.png)

| | One world | Worlds of 256 | Worlds of 32 |
|---|---|---|---|
| Peak host RAM at 1,024 robots | doesn't fit (~400 max) | 3.3 GB | **1.0 GB** |
| Largest crowd run | 384 | 2,048 | **16,384** (1.2 GB RAM, 3.2 GB GPU) |

Two fixes on our side mattered as much as MuJoCo Warp's settings:

- **Per-robot data must not scale with episode length.** Each robot first carried its own copy of its reference
  clip: ~8 MB per robot, 8 GB at 1,024. Store each clip once and give each robot an offset.
- **Don't build the whole crowd as one MjModel** if the physics runs in shards: 1,229 s at 2,048 robots vs 12 s
  for the per-world model (see [MuJoCo Warp](03-mujoco-warp.md#shard-the-scene-into-many-worlds)).

## Small policies: walking crowds

The same recipe on the 0.2M-parameter mjlab velocity policies (walking at 0.5 ± 0.25 m/s, random directions):

![Velocity policies: speed by method](../figures/velocity_scaling.png)

| 256 robots, one scene | Standard | GPU physics, CPU policy | Full GPU loop |
|---|---|---|---|
| Go1 | 0.70× | 2.43× | **2.94×** |
| G1 | 0.25× | 0.90× | **1.07×** |

| Bigger crowds | One robot per world, Newton | Fallen |
|---|---|---|
| 1,024 Go1 | 5.44× | 0 |
| 4,096 Go1 | 2.14× | 0 |
| 16,384 Go1 | 0.58× | 0 |
| 1,024 G1 | 3.29× | 0 |
| 4,096 G1 | **1.08×**, under 1 GB RAM | 0–1 |

## Batched RL throughput

For training (many independent environments, one robot each, policy in the loop), robot control-steps per second:

![Batched training throughput](../figures/velocity_batch_throughput.png)

| | Go1 | G1 |
|---|---|---|
| CPU, `mujoco.rollout`, 4 threads | 24.1k | 14.6k |
| MuJoCo Warp Newton, 1,024 worlds | 355k | 261k |
| MuJoCo Warp Newton, 4,096 worlds | **493k** | 311k |
| MuJoCo Warp Newton, 8,192 worlds | 392k | **454k** |
| MuJoCo Warp CG, 4,096 worlds | 171k | 118k |

**~0.5M robot-steps per second on one RTX 4060 Ti**, about 10,000× real time and 18–26× the 4-core CPU. Newton
beats CG ~3× here, the opposite of one big world.

## Getting a policy to scale: train it, then port it

NablaMimic had no public checkpoint, so we trained one with the authors' recipe on one rented H100 for an hour:

| Wall time | Normalised return | Clips failed (of 40) |
|---|---|---|
| 1.6 min | 0.51 | 22 |
| **7.8 min** | **0.83** | **0** |
| 58 min (final) | 0.895 | 0 |

That reproduces the authors' headline result (0.82 in 8 minutes). The checkpoint is public:
[robomotic/nablamimic-g1-lafan1](https://huggingface.co/robomotic/nablamimic-g1-lafan1) (CC BY-NC 4.0). Our port
into plain MuJoCo tracks at 0.038–0.051 rad, matching the authors' own evaluation (0.053), and two different
deliberate layout errors each make it fall within 3.3 s (see [Measuring](01-measuring.md#negative-controls-prove-the-good-result-isnt-luck)).

NablaMimic vs SONIC on the same crowds: **~2.5× lower joint error** (0.060 vs 0.155 rad), fewer falls, at a similar or
lower policy cost. SONIC is a general-purpose tracker; NablaMimic was trained on these clips.

[Next: Engines compared →](06-engines-compared.md)
