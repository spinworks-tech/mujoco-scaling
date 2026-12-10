# 4. Policy inference

[← MuJoCo Warp](03-mujoco-warp.md) · [Guide](../README.md) · [Next: Scaling to thousands →](05-scaling.md)

Once physics is fast, the policy and the plumbing around it become the bottleneck. This chapter covers where the
policy should run, how to feed it without copies, and which "think less" shortcuts survive a fidelity check.

## What a policy costs

One batched call, milliseconds:

| Policy | Parameters | CPU, 256 robots | GPU, 256 robots | GPU advantage |
|---|---|---|---|---|
| G1 velocity MLP | 0.22M | 0.60 | ~1–2 (round trip dominates) | CPU wins |
| PartyMimic | 9.2M | 19.5 | 0.75 | 26× |
| NablaMimic | 8.9M | 35.7 | 1.2 | 30× |
| SONIC encoder + decoder | 22.5M | 48.0 | 2.7 | 18× |

![Policy cost per batched call on CPU and GPU](../figures/policy_cost.png)

- On the CPU, a big tracker costs **75–190 µs per robot**: at 256 robots it's more than the physics.
- On the GPU it's **launch-bound and nearly flat up to 1,024 robots** (NablaMimic: 0.6 ms at 64, 1.8 ms at 1,024).
- A small MLP gains nothing from the GPU **unless the whole loop is there** (next section): the host↔device round
  trip costs more than the 2 µs per robot the MLP takes on the CPU. The break-even for a 0.2M MLP inside a CPU loop
  was ~256 robots.

Batching is always the first step: one `(N, obs_dim)` call beats N single-row calls by a wide margin, on any
device. Some deploy exports have the batch size baked in as 1 (SONIC's encoder needed a 20-node reshape patch;
PartyMimic's deploy ONNX is 1-D by design): re-export with a dynamic batch dimension, or run the network directly.

## Keep the whole loop on the GPU

The step that turned "GPU physics" into a large win: compute observations, run the policy, clip and write controls,
update histories and check terminations **on the GPU, directly on MuJoCo Warp's arrays**, then replay the physics
graph. The host only syncs every ~50 steps (contact count, blow-up check).

- Warp arrays are zero-copy PyTorch tensors via `wp.to_torch(...)` (qpos, qvel, sensordata, ctrl, xmat).
- Everything runs on **Warp's CUDA stream**, so there's no cross-stream synchronisation.

| | CPU loop | GPU loop | Gain |
|---|---|---|---|
| 256 Go1, velocity MLP | 2.43× | **2.94×** | +21% |
| 256 G1, velocity MLP | 0.90× | **1.07×** | +19%: real time |
| 256 NablaMimic, 32 per world | 1.84× | **2.31×** | +26% |
| 1,024 NablaMimic | 0.87× | **1.17×** | +34% |
| 2,048 NablaMimic | 0.52× | **0.71×** | +37% |
| 1,024 SONIC, 1 per world | 0.87× | **1.70×** | +95% |

The gain grows with N because the work removed (NumPy observations plus two host↔device copies per step) grows
linearly with N. Lockstep tests showed actions within 5e-7 of the host path.

One trap: after you write state into MuJoCo Warp, recompute kinematics before reading `xmat`/`xpos`, or the first
observation uses stale body poses.

## ONNX models on Warp's stream: IO binding

For an ONNX policy (SONIC ships as ONNX), use ONNX Runtime's CUDA provider with **IO binding on persistent torch
buffers**, and give it Warp's stream so its kernels queue behind the physics with no extra sync:

```python
stream = wp.stream_to_torch(wp.get_stream())  # MuJoCo Warp's CUDA stream; run torch code under torch.cuda.stream(stream)
opts = {"use_tf32": "0",  # see "TF32" below
        "has_user_compute_stream": "1", "user_compute_stream": str(stream.cuda_stream)}
so = ort.SessionOptions()
so.add_session_config_entry("session.intra_op.allow_spinning", "0")
sess = ort.InferenceSession("policy.onnx", so, providers=[("CUDAExecutionProvider", opts)])

x = torch.zeros((n, obs_dim), device="cuda")   # filled in place every step
y = torch.zeros((n, act_dim), device="cuda")
b = sess.io_binding()
b.bind_input(sess.get_inputs()[0].name, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
b.bind_output(sess.get_outputs()[0].name, "cuda", 0, np.float32, tuple(y.shape), y.data_ptr())
run_opts = ort.RunOptions()
run_opts.add_run_config_entry("disable_synchronize_execution_providers", "1")

sess.run_with_iobinding(b, run_opts)  # each control step
```

`import torch` before creating the session so cuDNN loads from the PyTorch wheels, and assert that
`sess.get_providers()[0] == "CUDAExecutionProvider"`: ONNX Runtime falls back to the CPU silently.

## TF32: free speed that breaks determinism

ONNX Runtime's CUDA provider **enables TF32 matmuls by default**. Actions then differ from the CPU by up to 0.11
(on random inputs), and robots that should behave identically drift apart: the cross-robot cache below fell from
97–99% hits to 39–49%. With `use_tf32=0` the GPU matches the CPU to 6e-6 at the same speed. In PyTorch, check
`torch.backends.cuda.matmul.allow_tf32` too.

## Precision: bf16 yes, int8 no

| Change | Speed | Fidelity |
|---|---|---|
| **bf16 / fp16 policy on the GPU** (NablaMimic, 1,024) | **+4%** (CG worlds) to **+12%** (Newton worlds, where policy is 25% of the step) | unchanged: 0.056 rad, same terminations |
| **bf16 policy on a bf16 CPU** (SONIC, 64, OpenVINO, [below](#bf16-on-the-cpu-passes-the-fall-test)) | policy 2–3× faster, run **+20–40%** | joint error +0–2%, falls 54 vs 52 of 640 |
| int8 weights, dynamic quantisation, CPU (SONIC, 64) | policy 1.5–1.8× faster, run +21–35% | joint error +25–36%, **falls double** (5 → 10 of 64) |

Precision of the actions themselves vs fp32: fp16 max |Δa| 7e-3, bf16 4.5e-2, and the robot doesn't notice. int8
moves the actions further than the policy tolerates; on a machine with a GPU, the fp32 GPU policy is faster and
exact anyway.

## Shortcuts that think less, and whether they survive

![SONIC policy shortcuts: speed vs falls](../figures/sonic_tricks_64.png)

### Run the encoder less often: keep (on the CPU)

SONIC and NablaMimic-style trackers split into an encoder (reads the reference motion) and a decoder (produces
actions). The encoder's input changes slowly. Running SONIC's encoder every 3rd step and holding its token:

| | CPU | GPU |
|---|---|---|
| Speed | **+19–23%** | +5% |
| Synced crowd | 0 falls, +0.002 rad | same |
| Mixed crowd | +4 falls of 64, +0.025 rad | same |

A keeper on the CPU, where the encoder is a quarter of the step. On the GPU the policy is so cheap there's nothing
left to save.

### Pipelining (act one step late): depends on the policy

Compute the action for step t+1 while physics runs step t, which adds one control step of latency:

- **Small velocity MLPs tolerate it.** 1 step of delay: 0 falls (the G1 even overshoots its speed slightly).
  2 steps: 15–16 of 16 fall.
- **SONIC does not.** 1 step of delay: falls 0 → 34 (synced crowd), 8 → 49 (mixed), 27 → 170 (256 robots).

Test your policy before you pipeline. And on a 4-core CPU the overlap barely pays anyway (threads contend; see
[CPU MuJoCo](02-cpu-mujoco.md#onnx-runtime-will-steal-your-physics-cores)). Running only the encoder in the
background bought +4% on the GPU and nothing on the CPU, and the extra staleness doubled falls in mixed crowds.
**Staleness, not threading, decides fidelity.**

### Cache actions: only for synchronised crowds

The idea: robots on the same floor see similar observations, so round each observation to the training noise level,
hash it, and reuse cached actions.

- **Safe rounding = the noise the policy was trained with.** Go1 absorbs it; the G1 is ~2× more sensitive and
  needs half that.
- **Hit rates are real but slow to build**: 5% after 10 s, 32% after 60 s for a Go1 at safe rounding, all from
  each robot revisiting its own gait cycle, none from other robots.
- **For small MLPs it can't win**: a Python dict lookup is ~1 µs per robot; the batched MLP is ~2 µs per robot. A
  miss costs more than no cache. Break-even is ~60% hits.
- **For SONIC on the CPU in a synchronised crowd it does win**: 99% encoder hits, policy cost −49%, **+22% RTF,
  identical tracking**. The hits are cross-robot: it's "compute once, broadcast", found automatically.
- **In mixed crowds, or with the policy on the GPU, it loses**: ≤ 4% hits with a 1,762-dim input, and hashing
  N × 1,762 inputs (1.5–2.9 ms) costs more than the GPU encoder it skips.

If you have a choreographed crowd, broadcast one action explicitly; otherwise skip caching.

### Level of detail: half-rate policy for distant robots

A "player" at the centre; the farthest fraction of robots re-plans every other step and holds its action in
between. Near robots were untouched, far robots lost 7–9% tracking accuracy, and the gain was only **+4–9%**,
because physics is ~75% of the step. bf16 alone gave more for free. Policy LOD only pays when the policy dominates
(big trackers on the CPU).

## OpenVINO instead of ONNX Runtime on the CPU: only on chips with bf16

Intel's OpenVINO is the route to Intel NPUs (the AI units in Core Ultra chips), so we ran every policy through it on
our 4-core desktop CPU first: OpenVINO 2026.5 vs ONNX Runtime 1.23, both fp32, same ONNX files. Outputs agree to
1e-5 (SONIC's encoder bit for bit: it emits discrete motion tokens). Speed, per synchronous call:

![OpenVINO vs ONNX Runtime](../figures/openvino_vs_ort.png)

| Network | Batch 1 | Batch 256 |
|---|---|---|
| Velocity MLP (0.2M) | 0.04 → 0.10 ms (0.4×) | 0.60 → 0.45 ms (**1.3×**) |
| SONIC encoder | 2.0 → 2.0 ms (1.0×) | 23.0 → 26.8 ms (0.86×) |
| SONIC decoder | 1.5 → 1.6 ms (0.97×) | 15.7 → 22.2 ms (0.71×) |

In the loop (CPU physics), SONIC crowds lose 4% (16 robots) to 11% (64) of their real-time factor; the velocity
crowd is unchanged, because its policy is under 1 ms of an 11 ms step. Tuning didn't help: we swept the
THROUGHPUT hint, thread and stream counts, CPU pinning, denormal flushing, TBB's partitioner and a zero-copy call
path. Default LATENCY mode was already the best; THROUGHPUT and 2 threads were 2× slower. OpenVINO also adds a fixed
~0.1 ms per call, which dominates tiny networks at batch 1.

Two practical notes:
- Compile one model per batch size (`model.reshape` before `compile_model`): NPUs only take static shapes, and the
  same code then runs unchanged on `device="NPU"`.
- Benchmarking with random inputs can crash a model that turns an observation slot into an index (SONIC's encoder
  does, through a ScatterND): use bounded inputs or recorded observations.

### On server CPUs the verdict flips

The same benchmark on five AWS CPUs (8 vCPUs each, batch 256, OpenVINO's speed-up over fp32 ONNX Runtime per call):

| Network | Ice Lake | Sapphire Rapids | Granite Rapids | AMD Zen 4 | Graviton4 (ARM) |
|---|---|---|---|---|---|
| Velocity MLP | 1.8× | 5.3× | 5.9× | 2.7× | 2.0× |
| SONIC encoder | 1.3× | 6.9× | 5.0× | 2.4× | 2.0× |
| SONIC decoder | 1.2× | 6.0× | 4.6× | 2.2× | 2.0× |
| Largest output difference | 8e-6 | 5e-2 | 5e-2 | 5e-2 | 8e-2 |

On every chip with bf16 instructions (Intel's AMX, Zen 4's AVX-512 BF16, Graviton4's SVE), **OpenVINO silently
computes in bf16**: that explains the 5e-2 differences and most of the speed. On 16 Sapphire Rapids cores, SONIC's
encoder drops from 9.4 ms to 1.1 ms per batch of 256. Without bf16 (Ice Lake) it stays exact and still wins 1.2–1.8×
at batch 256; our desktop chip, with only AVX2, is the odd one out.

### bf16 on the CPU passes the fall test

Faster is no use if robots fall, so we ran SONIC crowds in closed loop: 64 humanoids dancing mixed LAFAN1 clips,
CPU physics, 20 s, five random seeds, on Granite Rapids (AMX) and Zen 4 (AVX-512 BF16). Three runtimes: ONNX Runtime
fp32, OpenVINO's default (bf16 on these chips) and OpenVINO forced to fp32 as a control
(`INFERENCE_PRECISION_HINT=f32`).

![SONIC bf16 fall test](../figures/sonic_bf16_falls.png)

| Runtime | Fallen, of 640 | Joint error | Policy ms/step (Intel / AMD) | Real-time factor (Intel / AMD) |
|---|---|---|---|---|
| ONNX Runtime fp32 | 52 | 0.141 rad | 7.5 / 5.5 | 1.16 / 1.23 |
| **OpenVINO bf16** | **54** | 0.144 / 0.141 rad (+2% / 0%) | **2.4 / 2.9** | **1.65 / 1.47** |
| OpenVINO fp32 | 44 | 0.140 rad | 6.1 / 5.2 | 1.26 / 1.24 |

One seed alone swings a crowd between 2 and 10 falls, so 54 vs 52 is no difference. The fp32 control matters: once
robots start bumping into each other, any change in the last digit gives different falls (in a walking crowd, bf16
dropped 3, 3 and 0 robots on three chips while fp32 OpenVINO dropped 6 on all of them). Compare int8 on the same
crowd: twice the falls for a smaller speed-up ([Precision](#precision-bf16-yes-int8-no)).

![SONIC crowd speed by runtime](../figures/sonic_bf16_rtf.png)

The 64-robot crowd gains 40% on Intel (AMX) and 20% on AMD; with bf16, physics becomes three quarters of the step.
For a 0.2M-parameter velocity MLP there is nothing to gain in the loop: physics is ~7 ms per step and the policy
0.2–0.4 ms with any runtime.

So: on a desktop CPU without bf16, keep ONNX Runtime. On a server CPU with bf16, use OpenVINO's default for big
policies: 2–3× cheaper per step (3.2× on AMX, 1.9× on Zen 4) with the same falls. On Intel NPUs it is the only route, and there it would run the
policy while the CPU does physics.

## Verdict

| | Keep? |
|---|---|
| Batch every policy call | always |
| GPU policy for ≥ ~1M parameters | always |
| Whole loop on the GPU | always, once physics is on the GPU |
| IO binding on Warp's stream (ONNX) | yes |
| `use_tf32=0` | always |
| bf16 policy | yes: same falls on the GPU and on bf16 CPUs |
| Encoder every k-th step | CPU only |
| Pipelining | small MLPs only, after testing |
| int8 | only without a GPU, and it costs falls |
| Action cache | synchronised crowds on the CPU only |
| Policy LOD | only when the policy dominates the step |
| OpenVINO on the CPU | AVX2 desktop: no (0.4–1.3×); bf16 server chips: 2–8.5×, check falls; Intel NPUs: the only route |

[Next: Scaling to thousands →](05-scaling.md)
