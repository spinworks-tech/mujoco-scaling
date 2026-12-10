# 6. Engines compared

[← Scaling to thousands](05-scaling.md) · [Guide](../README.md) · [Next: Pitfalls →](07-pitfalls.md)

Same policy, same harness, only the physics swapped. The harness is upstream NablaMimic's own evaluation rollout
(policy, 4 × 5 ms physics, reward and termination in one jitted JAX `lax.scan`), with our checkpoint, robot *i* on
motion clip *i* mod 40, 500 control steps, fp32 matmuls, one robot per world.

![Physics engines compared](../figures/physics_backends.png)

| Humanoids | NablaEngine | MuJoCo Warp, training-size buffers | MuJoCo Warp, eval-size buffers | MJX |
|---|---|---|---|---|
| 64 | **33.3×** | – | 7.9× | 1.56× (133 s compile) |
| 1,024 | **7.54×** (2.65 ms per step) | 3.18× | 2.03× (9.7 GB GPU) | 0.094× (241 s compile) |
| 4,096 | **1.94×** | 0.88× | out of GPU memory | 0.022× |
| 16,384 | **0.48×** (2.2 GB GPU) | 0.22× | > 8 GB host RAM | – |

**0 falls in every run**: all four engines track the policy correctly.

## What the numbers say

- **NablaEngine** (NablaMimic's own fused, differentiable engine for the G1) is **2.2–2.4× the best MuJoCo Warp
  configuration** at every size and 1.5× our fully tuned MuJoCo Warp loop (4.95×) without leaving the training
  settings. TF32 matmuls add another 18–21% with 0 falls. It is also **bitwise deterministic**, run to run and
  across robots replaying the same clip. The catch: G1 only, flat ground, no robot-robot contact.
- **MuJoCo Warp's buffer sizes are worth 1.6×** at 1,024 robots, and decide whether 4,096 fits in 16 GB of GPU
  memory at all. Evaluation-size buffers (~1,000 contacts per world for 502 possible contact pairs, 2× MJX's
  padding) are generous; training-size buffers (64 contacts, 192 constraint rows) are enough for one robot on flat
  ground.
- **MJX is 80–88× slower than NablaEngine and 34–40× slower than MuJoCo Warp** for these scenes. It evaluates all
  502 contact pairs densely every substep and needs 2–10 minutes of XLA compilation per batch size. Not a
  contender for crowds of humanoids. On JAX's CPU backend it's worse: 20–60× slower than MuJoCo's threaded
  `rollout` on the same chip.
- **The harness isn't the bottleneck.** Our own PyTorch loop on MuJoCo Warp (2.82×) beat the JAX harness on the
  same engine (2.03×), so NablaEngine's lead comes from the engine.

## Determinism

Run the same 1,024-humanoid crowd twice on MuJoCo Warp and compare every robot's position bit for bit:

| | Bitwise identical? | Robots > 1 mm apart after 10 s |
|---|---|---|
| NablaEngine | **yes**, every run | 0 |
| MuJoCo Warp, Newton, 1 robot per world | no, from the first frame | 572 of 1,024 |
| MuJoCo Warp, CG, 32 per world (robots touching) | no | 1,024 of 1,024 |
| CPU MuJoCo | yes on one machine; across Intel and AMD only with an OpenVINO fp32 policy ([below](#determinism-across-cpus)) | – |

The statistics don't change (0.054 rad joint error and 34 terminations in both runs); individual robots do. That's
why one crowd can run cleanly once and explode the next time with identical settings.

<p align="center">
  <img src="../media/run_twice.webp" alt="The same 64-humanoid MuJoCo Warp crowd run twice; run 2 drawn in orange where it drifts more than 1 cm" width="100%">
</p>

The same 64-humanoid crowd on MuJoCo Warp, run twice from bit-identical states. Run 2 is drawn in orange where it
is more than 1 cm from run 1. Within 3 s all 64 are more than 1 mm apart; by 19 s one is 2.1 m away. Falls: 5 vs 4.
([Full-quality MP4](https://github.com/spinworks-tech/mujoco-scaling/releases/download/media-v1/run_twice_x.mp4).)

MuJoCo Warp 4.0.1 has a `Model.opt.deterministic` bitmask, but it doesn't help yet:

| Mask | Cost (64 robots) | Bitwise? |
|---|---|---|
| 0 (default) | 4.0 ms per step | no |
| 2: canonical constraint-row order | 4.0 ms | no |
| 4: order-invariant float atomics | **1,105 ms (275× slower), 7.9 GB GPU** | no |
| 7: everything, 1,024 robots | crash (int32-overflowing allocation) | – |

Bit 1 (sorting contacts) is an empty stub in this release, so contact order, and everything downstream, still
varies. **For reproducible crowds today, use CPU MuJoCo or NablaEngine.** Revisit when MuJoCo Warp implements the
contact sort.

### Determinism across CPUs

CPU MuJoCo is repeatable on one machine, but not across all machines. We ran one 64-humanoid crowd (CPU physics,
ONNX Runtime policy, 20 s) on five AWS CPUs and compared every frame with the Ice Lake run:

| vs Intel Ice Lake | Bitwise identical? | Robots > 1 mm apart | Falls |
|---|---|---|---|
| Intel Sapphire Rapids, Granite Rapids (same 8 vCPUs) | **yes**, end to end | 0 of 64 | 0 vs 0 |
| AMD Zen 4 | no, from the first frame | 62 of 64 | 0 vs 0 |
| Graviton4 (ARM) | no, from the first frame | 63 of 64 | **10** vs 0 |
| Sapphire Rapids, 32 vCPUs | no, from the first frame | 61 of 64 | 0 vs 0 |

- Three Intel generations agree bit for bit. AMD and ARM differ from the first frame, so the cause is in the
  math kernels, not accumulated drift, and on ARM it changes the outcome (10 falls instead of 0).
- The same Intel chip with more threads also differs: ONNX Runtime's sums are split differently.
- The cause is the policy's maths library, not MuJoCo. The same crowd with the policy in OpenVINO fp32 is
  bit-for-bit identical on all four x86 CPUs (Ice Lake, Sapphire Rapids, Granite Rapids, Zen 4):

| Policy runtime | 3 Intel generations | + AMD Zen 4 | + Graviton4 (ARM) |
|---|---|---|---|
| ONNX Runtime fp32 | identical | differs from the first frame | differs |
| **OpenVINO fp32** | identical | **identical** | differs |
| OpenVINO bf16 | identical on the two AMX chips (Ice Lake has no bf16) | differs | differs |

- **Rule: with ONNX Runtime, CPU results reproduce bit for bit only on the same vendor and thread count. With
  OpenVINO fp32 they reproduce across Intel and AMD; ARM still differs.** Compare across machines with a
  tolerance, and rerun fall-count checks on each new CPU.

## Which engine when

| You need | Use |
|---|---|
| < ~25 robots per scene, or exact reproducibility with contact | CPU MuJoCo (+ thread pool) |
| Robots that touch each other, hundreds to thousands | MuJoCo Warp, CG, sharded and re-tiled |
| Many independent robots, any robot model | MuJoCo Warp, Newton, 1 robot per world |
| Fastest possible G1 on flat ground, bitwise reproducible | NablaEngine |
| Large crowds of contact-rich humanoids in JAX | not MJX: use MuJoCo Warp from JAX |

[Next: Pitfalls →](07-pitfalls.md)
