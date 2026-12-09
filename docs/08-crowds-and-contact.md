# 8. Crowds and contact

[← Pitfalls](07-pitfalls.md) · [Guide](../README.md)

Almost every locomotion policy is trained alone. Put a crowd of them in one scene and they meet. This chapter is
about what that does to fidelity and to cost.

## Policies trained alone, meeting at speed

64 robots at 0.25 robots/m², CPU MuJoCo (reference contacts), 20 s. Fallen at the end:

| Robot | Direction | 0.25 m/s | 0.5 m/s | 0.75 m/s | 1.0 m/s | RTF at 1.0 m/s |
|---|---|---|---|---|---|---|
| G1 | same direction (nobody meets) | 0 | 0 | 0 | 0 | 1.19× |
| G1 | head-on lanes | 0 | 0 | **21** | **27** | 1.09× |
| G1 | everyone converges | 0 | 3 | **48** | **40** | **0.23×** |
| Go1 | same direction | 0 | 0 | 0 | 0 | 3.15× |
| Go1 | head-on lanes | 0 | 0 | 0 | 0 | 2.91× |
| Go1 | everyone converges | 0 | 0 | 2 | 5 | 0.93× |

![Falls vs approach speed](../figures/contact_falls.png)

- **Humanoids fall when they meet at walking speed**: none up to 0.5 m/s, then a third (head-on) to three
  quarters (pile-up) at 0.75–1 m/s. Walking in the same direction nobody falls at any speed, so it's the
  collisions, not the speed.
- **Quadrupeds shrug it off**: 0 falls head-on, at most 5 of 64 in a pile-up.
- **Pile-ups are also the expensive case**: physics cost per step rises 3–5× as contacts pile up (G1 1.19× → 0.23×
  real time). Benchmark your worst case, not your average one.

For interacting humanoid crowds: keep speeds ≤ 0.5 m/s, or train with neighbours.

## Fine-tuning against shoves

Same policy, same observations (it still can't see the others coming), fine-tuned 1 h on one GPU with an
"intruder": a 35 kg capsule that walks into the robot at 0.3–1.5 m/s. G1s converging, fallen of 64 after 20 s:

| Policy | 0.75 m/s | 1.0 m/s |
|---|---|---|
| Published, trained alone | 48 | 40 |
| Plain fine-tune, same length (control) | 17 | 32 |
| Fine-tuned against the intruder | **0** | **8** |

<p align="center">
  <img src="../media/contact_before_after.webp" alt="64 humanoids converge at 0.75 m/s: 48 fall with the published policy, 0 after fine-tuning against shoves" width="60%">
</p>

Top: the published policy. Bottom: the same policy after the intruder fine-tune. Fallen robots turn red.
([Full-quality MP4](https://github.com/spinworks-tech/mujoco-scaling/releases/download/media-v1/contact_before_after_x.mp4).) It learned to take a hit and keep its feet, not to avoid
the hit; avoiding needs neighbours in the observations.

## Limbs cause most falls

In a 256-G1 crowd, full collision geometry gave 22 falls; feet + torso only gave 1. Most falls were arms and shins
catching neighbours: something no policy saw in training. Trimmed geometry is cheaper **and** more realistic for
policies trained alone. See [CPU MuJoCo](02-cpu-mujoco.md#collision-level-of-detail-the-best-trick-we-found).

## The solver matters only when robots touch

512 SONIC humanoids, fallen after 30 s:

| | No robot contact (1 per world) | Robots touching (32 per world) |
|---|---|---|
| MuJoCo Warp Newton × 10 | 7.4% | 10.2% |
| MuJoCo Warp CG × 30 | 8.0% | **14.6%** |
| MuJoCo Warp CG × 50 | 8.0% | 10.2% |
| CPU MuJoCo Newton (reference) | – | 10.4% |

CG × 30 doesn't converge in pile-ups; × 50 matches the CPU exactly. NablaMimic, trained in MuJoCo Warp, is fine
at CG × 20.

![Falls by physics method](../figures/falls_by_physics.png)

## How often do robots actually touch?

In a 256-humanoid crowd tracking dance, run and fight clips for 30 s, **195 robots touched another robot**: 164
distinct pairs. If you shard the scene, re-partition by position every second to keep most of those contacts. See
[MuJoCo Warp](03-mujoco-warp.md#re-tiling-sharding-without-losing-contacts).

## Mixed fleets

Go1 quadrupeds and G1 humanoids can share one scene, each fleet with its own policy at its own control rate (Go1
every 4 substeps, G1 every 2). 64 robots, 20 s, fallen:

<p align="center">
  <img src="../media/mixed_pileup.webp" alt="32 robot dogs and 32 humanoids converge; 9 humanoids and 1 dog fall" width="100%">
</p>

32 dogs (blue) and 32 humanoids walk to the same spot; fallen robots turn red. 9 humanoids fall, 1 dog.
([Full-quality MP4](https://github.com/spinworks-tech/mujoco-scaling/releases/download/media-v1/mixed_pileup_x.mp4).)

| Scene | Contact options | Converging | Random directions |
|---|---|---|---|
| 64 G1 | G1's own | 3 / 64 | 1 / 64 |
| 64 G1 | Go1's | **37 / 64** | 0 / 64 |
| 64 Go1 | either | 0 / 64 | 0 / 64 |
| 32 Go1 + 32 G1 | G1's | Go1 1, **G1 9 / 32** | Go1 0, G1 1 |

- **Walking past each other, mixing is harmless.**
- **In a pile-up, dogs trip humanoids**: 28% of the G1s fell vs 5% in a pure-G1 pile-up. A small robot underfoot is
  new to the humanoid policy.
- **Global contact options decide humanoid stability in pile-ups.** The two robots were trained with different
  friction cones and `impratio` (Go1: elliptic, 10; G1: pyramidal, 1), and a scene has only one setting. The Go1
  doesn't care; the G1 does. Use the most sensitive robot's options.

[← Back to the guide](../README.md)
