<h1 align="center">MuJoCo at Scale</h1>

<p align="center">
  <b>Thousands of learned-policy humanoids on one gaming GPU.</b><br>
  A field guide to making MuJoCo, MuJoCo Warp and policy inference fast, measured on real crowds.
</p>

<p align="center">
  <img src="media/hero_256_humanoids.webp" alt="256 humanoids, each tracking its own motion-capture clip, 2.2x real time" width="100%">
</p>

<p align="center">
  <b>1,024 humanoids at 5× real time</b> &nbsp;·&nbsp; <b>16,384 in one simulation</b> &nbsp;·&nbsp;
  <b>165× faster than the standard setup</b> &nbsp;·&nbsp; one RTX 4060 Ti, 4 CPU cores, 16 GB RAM
</p>

---

We put N Unitree **G1** humanoids and **Go1** quadrupeds into **one** MuJoCo scene, each driven by its own
learned policy (small velocity MLPs, the 9.1M-parameter NablaMimic motion tracker, NVIDIA's 22.5M-parameter SONIC),
and pushed it from a few dozen robots to sixteen thousand. Every speed-up here was checked for **fidelity** too:
the same falls and the same tracking error as the reference, or it doesn't count.

This repository holds what we learned: the numbers, the charts, the traps, and the settings that work.

## Standard vs optimised, same 60 seconds of wall-clock time

<p align="center">
  <img src="media/g1_standard_vs_optimized.webp" alt="256 G1 humanoids: standard setup at 0.24x real time vs optimised at 1.00x" width="100%">
</p>

Left: CPU MuJoCo, full collision geometry, policy on the CPU, **0.24× real time**. Right: MuJoCo Warp, trimmed
collision geometry, observation + policy + physics all on the GPU, **real time, 0 falls**. Same 256 robots, same
policy. ([Go1 version](media/go1_standard_vs_optimized.webp), full-quality MP4s on the
[release page](../../releases/tag/media-v1).)

## Headline results

| Humanoids (NablaMimic, mixed dance / run / fight clips) | Standard setup | Best setup |
|---|---|---|
| 256 | 0.17× real time | **2.31×**, robots can touch each other |
| 1,024 | 0.03× | **1.17×** with contact · **4.95×** without · **7.5×** on NablaEngine |
| 16,384 | – | **0.39×** (0.48× on NablaEngine), 1.2 GB RAM, 3.2 GB GPU |
| Start-up time, 2,048 robots | – | **12 s** (was 20 min) |
| Batched RL throughput (Go1) | 24k robot-steps/s (4-core CPU) | **~500k robot-steps/s** |

<p align="center">
  <img src="figures/nabla_ladder_256.png" alt="Each optimisation step for 256 humanoids" width="49%">
  <img src="figures/best_by_size.png" alt="Fastest setup by crowd size" width="49%">
</p>

"Standard setup" = CPU `mj_step` plus one batched policy forward per control step: what most people run first.

## Every result, as a dataset

All 180 measured configurations, including the ones that didn't pay (caches, pipelining, int8, compiler flags,
MJX, runs that ran out of memory), are on Hugging Face as a filterable leaderboard:
**[interactive leaderboard](https://huggingface.co/spaces/spinworks-tech/mujoco-crowd-bench)** (raw data:
[spinworks-tech/mujoco-crowd-bench](https://huggingface.co/datasets/spinworks-tech/mujoco-crowd-bench)). Each row
has its speed, falls, tracking error and whether the robots could still touch each other, and passes or fails a
fidelity gate against the standard setup.

## The ten rules

The short version of everything in [docs/](docs/). Each links to the measurements behind it.

1. **Measure speed and fidelity together, and keep a negative control.** A faster simulation that drops more
   robots is not faster. → [Measuring](docs/01-measuring.md)
2. **Below ~25 robots per scene stay on the CPU; above, go to MuJoCo Warp.** The GPU costs ~3 ms per step even
   when it has nothing to do. → [CPU MuJoCo](docs/02-cpu-mujoco.md)
3. **Trim collision geometry to feet and torso, and delete (don't disable) the rest.** 18–28% less physics,
   humanoid falls in a crowd 22 → 1, half the geoms. → [CPU MuJoCo](docs/02-cpu-mujoco.md)
4. **Pick the solver by world size, not by habit.** In one big world Newton was 5× *slower* on the GPU than the CPU
   and CG 4× *faster*; in one-robot worlds Newton wins by 2.5×. → [MuJoCo Warp](docs/03-mujoco-warp.md)
5. **Split big scenes into many small worlds**, then re-partition by position every second to keep 81–92% of
   robot-robot contacts. Faster even when memory isn't the problem. → [MuJoCo Warp](docs/03-mujoco-warp.md)
6. **Keep the whole control loop on the GPU.** Observations, policy and physics on one CUDA stream, no host copies:
   +16–37%, growing with N. → [Policy inference](docs/04-policy-inference.md)
7. **Big policies belong on the GPU, small ones don't care.** A 9–22M-parameter policy is 18–30× cheaper there;
   a 0.2M MLP loses to the transfer. → [Policy inference](docs/04-policy-inference.md)
8. **Turn TF32 off.** ONNX Runtime's CUDA provider enables it by default and identical robots drift apart.
   → [Pitfalls](docs/07-pitfalls.md)
9. **Size Warp's buffers to what the scene needs.** Worth 1.6× on its own, and the difference between 4,096
   robots fitting in GPU memory or not. → [Engines compared](docs/06-engines-compared.md)
10. **Check for instability every step.** MuJoCo resets a diverged simulation silently and keeps going; MuJoCo Warp
    crowds are not run-to-run deterministic. → [Pitfalls](docs/07-pitfalls.md)

## The guide

| | Chapter | What's in it |
|---|---|---|
| 1 | [Measuring](docs/01-measuring.md) | Real-time factor, fidelity metrics, negative controls, a benchmark harness that can't crash the machine |
| 2 | [CPU MuJoCo](docs/02-cpu-mujoco.md) | Collision LOD, the hidden thread pool, ONNX Runtime thread contention, CPU vs GPU crossover, ray casts, compiler flags, which cloud CPU |
| 3 | [MuJoCo Warp](docs/03-mujoco-warp.md) | Solvers, iterations, contact buffers, the N² memory wall, sharded worlds, re-tiling, timesteps |
| 4 | [Policy inference](docs/04-policy-inference.md) | GPU loop, IO binding on Warp's stream, precision, caching, encoder rate, latency tolerance, OpenVINO |
| 5 | [Scaling to thousands](docs/05-scaling.md) | The whole journey from 0.03× to 4.95×, memory, start-up time, batched RL throughput |
| 6 | [Engines compared](docs/06-engines-compared.md) | MuJoCo CPU, MuJoCo Warp, MJX and NablaEngine on the same harness |
| 7 | [Pitfalls](docs/07-pitfalls.md) | Every trap that cost us real time, and how to avoid it |
| 8 | [Crowds and contact](docs/08-crowds-and-contact.md) | What happens when policies trained alone meet each other |

<p align="center">
  <img src="media/crowd_64_still.png" alt="64 humanoids dancing, running and fighting" width="100%">
</p>

## Setup used for every number

| | |
|---|---|
| GPU | NVIDIA RTX 4060 Ti, 16 GB |
| CPU / RAM | 4 cores, 16 GB |
| Physics | MuJoCo 4.0.1, MuJoCo Warp 4.0.1 (warp-lang 1.17), MJX 3.17, NablaEngine |
| Inference | ONNX Runtime 1.23 (CPU) / 1.24.4 (CUDA), OpenVINO 2026.5 (CPU), PyTorch 2.10, JAX 0.12 |
| Robots | Unitree G1 (29 DoF) and Go1 from [mjlab](https://github.com/mujocolab/mjlab) |
| Policies | mjlab velocity MLPs (0.2M), [NablaMimic](https://github.com/sailab-ai/NablaMimic) (9.1M, trained by us, [checkpoint](https://huggingface.co/robomotic/nablamimic-g1-lafan1)), [SONIC](https://huggingface.co/nvidia/GEAR-SONIC) (22.5M), [PartyMimic](https://github.com/Roboparty/PartyMimic) (9.2M) |
| Motions | LAFAN1 retargeted to the G1 (40 clips: walk, run, dance, jump, fight, fall and get up) |

RTF (real-time factor) = simulated seconds ÷ wall-clock seconds; 1.0× is real time. Humanoids are controlled at
50 Hz (G1 velocity policy: 100 Hz), Go1 at 50 Hz, physics at 5 ms.

## Credits

Built on [MuJoCo](https://github.com/google-deepmind/mujoco) and
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [mjlab](https://github.com/mujocolab/mjlab),
[NablaMimic / NablaEngine](https://github.com/sailab-ai/NablaMimic), NVIDIA
[GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) and
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl),
[PartyMimic](https://github.com/Roboparty/PartyMimic), and the
[LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) dataset by Ubisoft La Forge.

Text and figures: [CC BY 4.0](LICENSE). The videos show motion derived from LAFAN1 (non-commercial).

<p align="center"><sub>by <a href="https://github.com/spinworks-tech">spinworks-tech</a></sub></p>
