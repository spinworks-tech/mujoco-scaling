# 7. Pitfalls

[← Engines compared](06-engines-compared.md) · [Guide](../README.md) · [Next: Crowds and contact →](08-crowds-and-contact.md)

Every item here cost us hours. Most fail silently.

## MuJoCo resets a diverged simulation and keeps going

When accelerations go NaN or Inf, MuJoCo **resets `mjData` (time back to 0) and continues**, with a warning
counter but no exception. Our loop `while d.time < duration` therefore never ended: one benchmark ran for 15 hours
46 minutes overnight.

Check every step:

```python
if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.isfinite(d.qpos).all():
    raise RuntimeError(f"simulation unstable at t={d.time:.3f}")
```

On MuJoCo Warp check every ~50 steps from the host (speed, NaN, contact count vs capacity), and wrap every
benchmark in `timeout`.

## ONNX Runtime turns on TF32 on the GPU

Identical robots drift apart; action caches stop hitting. Pass `use_tf32=0` to the CUDA execution provider. See
[Policy inference](04-policy-inference.md#tf32-free-speed-that-breaks-determinism).

## ONNX Runtime falls back to the CPU silently

If the CUDA provider can't load (wrong wheel, missing cuDNN), the session runs on the CPU without an error. Assert
`sess.get_providers()[0] == "CUDAExecutionProvider"`. When `onnxruntime` and `onnxruntime-gpu` are both
installed, the CPU wheel shadows the GPU one: keep only one installed. `import torch` first if cuDNN comes from the
PyTorch wheels.

## ONNX Runtime's spinning threads starve `mj_step`

Physics ran 2× slower until `session.intra_op.allow_spinning = 0`. See
[CPU MuJoCo](02-cpu-mujoco.md#onnx-runtime-will-steal-your-physics-cores).

## ONNX Runtime aborts at interpreter exit

With ONNX Runtime's CUDA provider sharing a process with MuJoCo Warp and PyTorch, teardown can abort in
`cudaFreeHost` after the others have released CUDA. Print and flush results, then `os._exit(0)`.

## MuJoCo Warp's `put_model` memory grows with the square of the scene

A 512-humanoid world needs ~14.6 GB of host RAM for a few seconds during upload. It took our 16 GB machine down.
Run big jobs in a RAM-capped cgroup and shard the scene. See
[MuJoCo Warp](03-mujoco-warp.md#the-quadratic-memory-wall).

## Contact buffer overflow explodes the scene, sometimes

A humanoid lying down touches the floor with every capsule; contacts grow faster than robots fall; the buffer
overflows; dropped contacts let bodies interpenetrate; the scene explodes (speeds of 4,940 m/s). And because MuJoCo
Warp isn't deterministic, **the same config and seed exploded in one run and ran clean in the next**. Trimmed
collision geometry, bigger buffers sized for the worst case, and resetting fallen robots fixed it in practice.

## Too few CG iterations look like a speed-up

CG × 15 gave 1.48× real time on 256 humanoids, then 150 of them fell. Always check falls when tuning iterations.
See [MuJoCo Warp](03-mujoco-warp.md#iterations-enough-not-more).

## Stale kinematics after writing state

After writing qpos into MuJoCo Warp (reset, re-tiling), run kinematics before reading `xmat` or `xpos`, or the next
observation uses old poses.

## Per-robot copies of shared data

Each robot carried its own copy of its motion clip: 8 GB at 1,024 robots, more than the physics. Share read-only
data and index it.

## Fixed-cap rejection sampling for spawn points

Placing 16,384 robots with a minimum distance failed with a fixed 20,000-try cap, and a per-point Python distance
loop was O(n²) (> 5 minutes). Scale tries with n (20·n) and vectorise the distance check: 6.6 s.

## MuJoCo's arena can run out in pile-ups

A mixed crowd piling into one spot overflowed MuJoCo's stack arena (`mj_stackAlloc` in `PrimalAllocate`) at
4 MB per robot. Size `memory` in the MJCF for the worst-case pile-up (we use 16 MB per robot).

## One scene, one set of global contact options

`cone`, `impratio` and friction settings are global to a scene. Two robots trained with different options can't
both get their own: under the Go1's elliptic cones and impratio 10, a G1 pile-up lost 37 of 64 robots (3 under
its own options). See [Crowds and contact](08-crowds-and-contact.md#mixed-fleets).

## Deploy ONNX files with batch size 1 baked in

SONIC's encoder needed a 20-node reshape patch; PartyMimic's deploy ONNX takes 1-D inputs by design. Verify that a
batched call equals per-row calls before trusting it.

## Small commands can mean "stand still"

A G1 velocity policy commanded at 0.25 m/s stood still (0.005 m/s): small commands fall in the zone its training
treated as "stand". Measure achieved speed, not just falls.

## A self-built libmujoco crashes in MjSpec

Swapping a gcc-built `libmujoco.so` under the pip wheel's Python bindings loads fine, steps XML models fine, and
segfaults the moment anything touches `MjSpec`. The wheel's bindings and library are linked against LLVM's libc++
(statically); gcc uses libstdc++, whose `std::string` has a different layout, and the spec API passes C++ objects
across that boundary. Rebuild the bindings with the same compiler, from the `mujoco-core` sdist on PyPI (it ships
the generated sources the GitHub tree lacks). Building `specs.cc` with LTO needs ~6 GB of RAM in one job. And see
[CPU MuJoCo](02-cpu-mujoco.md#compiling-mujoco-for-your-cpu-dont-bother) before deciding a rebuild is worth it.

## Benchmarks on a shared machine

A package install running in the background inflated one set of our policy timings by 20–40%, with no sign of
it in the output. Wait
for a quiet machine before each run and record the peak load during it. See
[Measuring](01-measuring.md#a-benchmark-harness-that-cant-take-the-machine-down).

## Upstream base images can shadow your CUDA libraries

When training NablaMimic in the cloud, a CUDA 12.8 base image shadowed the lockfile's 12.9 libraries, cuSPARSE
failed to load and **JAX silently fell back to the CPU** on an H100. Run a cheap preflight on a small GPU and
assert the device inside the container before every paid run.

[Next: Crowds and contact →](08-crowds-and-contact.md)
