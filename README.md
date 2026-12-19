# Equilibre: JAX-Native Generals.io RL

Equilibre is a JAX-native Generals.io environment and training system for
single-policy EfficientZero learning and AlphaStar-style league training.

## Architecture

```mermaid
flowchart LR
    Env["Generals environment"] --> Obs["Fog-of-war observation history"]
    Obs --> Rep["ConvGRU representation"]
    Rep --> PV["Factorized policy + value"]
    PV --> Search{"Search mode"}
    Search --> Std["Gumbel sampled search"]
    Search --> Hybrid["Action/chance beam search"]
    Rep --> Dyn["Afterstate → chance → outcome dynamics"]
    Dyn --> Std
    Dyn --> Hybrid
    Std --> Action["Option · source · direction · split"]
    Hybrid --> Action
    Action --> Env

    Env -. "training-only labels" .-> Aux["Belief + opponent auxiliary heads"]
    Env --> Replay["Trajectory and search targets"]
    Replay --> Loss["Policy · value · prefix · consistency · auxiliary losses"]
    Aux --> Loss
    Loss --> Rep
    League["AlphaStar league + PFSP"] --> Env
```

The policy preserves the complete strategic-option, source-cell, direction,
and full/half-split action space. Authoritative enemy state is used only for
auxiliary training labels and is never exposed to policy inference or search.

## 1. Install and verify

Python 3.9 or newer is required:

```bash
uv sync
PYTHONPATH=. uv run --with pytest pytest -q
PYTHONPATH=. uv run python -c "import jax; print(jax.default_backend(), jax.local_devices())"
```

JAX requires an accelerator-specific installation. Follow the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
if the device list does not contain the expected GPU or TPU.

## 2. Search configuration

Standard search is the recommended baseline. It samples stochastic latent
trajectories using vectorized Gumbel candidate allocation:

```bash
--search_mode standard --num_candidates 16 --num_simulations 32 --depth 4
```

Hybrid search expands likely policy actions and chance outcomes, then retains a
fixed-width beam:

```bash
--search_mode hybrid \
  --beam_width 4 --action_branches 2 --chance_branches 2 \
  --num_candidates 16 --num_simulations 32 --depth 4
```

Hybrid search usually lowers trajectory variance but uses more memory. Compare
search modes by league Elo at equal wall-clock time. `Env SPS` means completed
environment transitions per second, including search and optimization; it does
not mean simulations per second.

## 3. Google Colab: common preparation

Select **Runtime → Change runtime type**, then select either an NVIDIA GPU or
TPU. Mount Drive so checkpoints survive runtime disconnections:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Clone the project into Drive and install it:

```bash
!git clone https://github.com/tyfleming/equilibre.git /content/drive/MyDrive/equilibre
%cd /content/drive/MyDrive/equilibre
!python -m pip install -q -e .
```

For an existing checkout:

```bash
%cd /content/drive/MyDrive/equilibre
!git pull --ff-only
!python -m pip install -q -e .
```

## 4. Google Colab with an NVIDIA GPU

### Verify the GPU

```python
import jax
print(jax.__version__)
print(jax.default_backend())
print(jax.local_devices())
```

The backend must report `gpu`. A T4 has efficient FP16 tensor cores but no
native BF16 tensor cores; because this project exposes `float32` or `bfloat16`,
start with `float32` on T4. L4/A100 users should benchmark `bfloat16`.

### Single-policy GPU training: complete parameter set

```bash
%cd /content/drive/MyDrive/equilibre
!PYTHONPATH=. python train_rl.py \
  --height 18 \
  --width 18 \
  --mountains 28 \
  --cities 12 \
  --num_envs 64 \
  --steps_per_rollout 128 \
  --steps 5000 \
  --learning_rate 0.00025 \
  --batch_size 256 \
  --ent_coef 0.01 \
  --save_interval 100 \
  --save_path checkpoints/generals_efficientzero.params \
  --reward_shaping_coef 0.00001 \
  --offensive_shaping_coef 0.00005 \
  --devices 0 \
  --attention axial \
  --trunk residual \
  --features 48 \
  --ppo_epochs 3 \
  --precision float32 \
  --num_simulations 32 \
  --depth 4 \
  --num_candidates 16 \
  --num_chance_codes 8 \
  --search_mode standard \
  --beam_width 4 \
  --action_branches 2 \
  --chance_branches 2 \
  --checkpoint_dir checkpoints/train_state \
  --checkpoint_keep 3 \
  --resume \
  --no-distributed
```

### AlphaStar league GPU training: complete parameter set

```bash
%cd /content/drive/MyDrive/equilibre
!PYTHONPATH=. python train_league.py \
  --height 18 \
  --width 18 \
  --steps 5000 \
  --save_interval 20 \
  --eval_interval 10 \
  --num_envs 16 \
  --steps_per_rollout 64 \
  --batch_size 128 \
  --mountains 28 \
  --cities 12 \
  --reward_shaping_coef 0.00001 \
  --offensive_shaping_coef 0.00005 \
  --log_interval 5 \
  --attention axial \
  --trunk residual \
  --features 48 \
  --ppo_epochs 3 \
  --precision float32 \
  --num_simulations 32 \
  --depth 4 \
  --num_candidates 16 \
  --num_chance_codes 8 \
  --search_mode standard \
  --beam_width 4 \
  --action_branches 2 \
  --chance_branches 2 \
  --eval_steps 500 \
  --seed 42 \
  --resume \
  --retire_threshold 0.7 \
  --retire_min_games 8 \
  --max_exploiter_steps 500 \
  --historical_eval_count 4 \
  --training_history_count 16 \
  --main_self_play_prob 0.2 \
  --main_exploiter_prob 0.2 \
  --checkpoint_dir checkpoints/league_state \
  --checkpoint_keep 3 \
  --league_agent_mode vectorized
```

For GPU out-of-memory errors, reduce `--num_envs`, `--batch_size`, `--features`,
or `--num_simulations`, in that order.

## 5. Google Colab with a TPU

### Verify the TPU

Use a current Colab TPU runtime, then run:

```python
import jax
print(jax.__version__)
print(jax.default_backend())
print(jax.local_devices())
print("TPU devices:", jax.device_count())
```

The backend must report `tpu`. Colab TPU runtimes normally include compatible
JAX and `libtpu`; do not replace them unless imports or device discovery fail.

### Single-policy TPU training: complete parameter set

`train_rl.py` shards across all visible JAX devices when `--devices 0` is used.
`--num_envs` is the global environment count and must be divisible by the
global device count.

```bash
%cd /content/drive/MyDrive/equilibre
!PYTHONPATH=. python train_rl.py \
  --height 18 \
  --width 18 \
  --mountains 28 \
  --cities 12 \
  --num_envs 128 \
  --steps_per_rollout 128 \
  --steps 5000 \
  --learning_rate 0.00025 \
  --batch_size 512 \
  --ent_coef 0.01 \
  --save_interval 100 \
  --save_path checkpoints/generals_efficientzero_tpu.params \
  --reward_shaping_coef 0.00001 \
  --offensive_shaping_coef 0.00005 \
  --devices 0 \
  --attention axial \
  --trunk residual \
  --features 48 \
  --ppo_epochs 3 \
  --precision bfloat16 \
  --num_simulations 32 \
  --depth 4 \
  --num_candidates 16 \
  --num_chance_codes 8 \
  --search_mode standard \
  --beam_width 4 \
  --action_branches 2 \
  --chance_branches 2 \
  --checkpoint_dir checkpoints/train_state \
  --checkpoint_keep 3 \
  --resume \
  --no-distributed
```

For a multi-host v5e slice, change `--no-distributed` to `--distributed` and
launch the same command on every TPU VM. Cloud TPU metadata supplies the
coordinator, process count, and process ID automatically. For environments
without metadata, provide them explicitly on each host:

```bash
--distributed \
--coordinator_address 10.0.0.1:1234 \
--num_processes 4 \
--process_id 0
```

Only `--process_id` changes between hosts. Multi-host jobs must use
`--devices 0`. The supported topology is discovered at runtime, so the same
script covers 1, 4, or 8 chips on one host and homogeneous 16–256 chip v5e
slices across hosts.

TPU compilation is sensitive to static shapes. Keep board dimensions, batch
sizes, search widths, and depth fixed during a run. For HBM exhaustion, reduce
`--batch_size`, `--num_envs`, `--features`, or hybrid branch widths.

### AlphaStar league TPU training: complete parameter set

The current league script uses a single JAX device and does not shard its three
learners across all TPU devices. It runs on TPU, but a GPU is generally more
cost-effective until league-level `pmap`/sharding is implemented.

```bash
%cd /content/drive/MyDrive/equilibre
!PYTHONPATH=. python train_league.py \
  --height 18 \
  --width 18 \
  --steps 5000 \
  --save_interval 20 \
  --eval_interval 10 \
  --num_envs 32 \
  --steps_per_rollout 64 \
  --batch_size 128 \
  --mountains 28 \
  --cities 12 \
  --reward_shaping_coef 0.00001 \
  --offensive_shaping_coef 0.00005 \
  --log_interval 5 \
  --attention axial \
  --trunk residual \
  --features 48 \
  --ppo_epochs 3 \
  --precision bfloat16 \
  --num_simulations 32 \
  --depth 4 \
  --num_candidates 16 \
  --num_chance_codes 8 \
  --search_mode standard \
  --beam_width 4 \
  --action_branches 2 \
  --chance_branches 2 \
  --eval_steps 500 \
  --seed 42 \
  --resume \
  --retire_threshold 0.7 \
  --retire_min_games 8 \
  --max_exploiter_steps 500 \
  --historical_eval_count 4 \
  --training_history_count 16 \
  --main_self_play_prob 0.2 \
  --main_exploiter_prob 0.2 \
  --checkpoint_dir checkpoints/league_state \
  --checkpoint_keep 3 \
  --league_agent_mode host_sequential
```

## 6. Smoke test before a long run

Use these substitutions with either training command:

```bash
--height 8 --width 8 --mountains 10 --cities 4 \
--num_envs 4 --steps_per_rollout 8 --batch_size 16 \
--features 16 --attention none --num_simulations 4 --depth 2 --steps 2
```

The first invocation compiles the complete training step. Compilation time is
reported separately and is not included in steady-state SPS.

## 7. Modal GPU training

Modal is an alternative managed compute backend for NVIDIA GPUs. It does not
provide TPU workers. The launcher builds a CUDA-enabled JAX image, uploads the
current local source, and persists checkpoints and league state in the
`equilibre-training` Modal Volume.

Install and authenticate the Modal CLI once:

```bash
uv sync --extra modal
uv run --extra modal modal setup
```

Run the complete A10 smoke-test sequence—including launch, Volume inspection,
download, and log validation—with one dedicated script:

```bash
uv run --extra modal python scripts/run_modal_smoke.py --setup
```

After initial authentication, omit `--setup`. Override resources when needed:

```bash
uv run --extra modal python scripts/run_modal_smoke.py \
  --gpu L40S --cpu 12 --memory 49152
```

Start detached single-policy training on an L40S:

```bash
uv run --extra modal modal run --detach modal_train.py \
  --mode rl \
  --gpu L40S \
  --cpu 12 \
  --memory 49152 \
  --xla-memory-fraction 0.90 \
  --timeout-hours 24 \
  --run-name rl-l40s \
  --arguments "--height 18 --width 18 --num_envs 64 \
    --steps_per_rollout 128 --batch_size 256 --steps 5000 \
    --features 48 --attention axial --precision bfloat16 \
    --num_simulations 32 --depth 4 --num_candidates 16 \
    --num_chance_codes 8 --search_mode standard"
```

Start detached league training on an A100-80GB:

```bash
uv run --extra modal modal run --detach modal_train.py \
  --mode league \
  --gpu A100-80GB \
  --cpu 16 \
  --memory 65536 \
  --xla-memory-fraction 0.90 \
  --timeout-hours 24 \
  --run-name league-a100 \
  --arguments "--height 18 --width 18 --num_envs 16 \
    --steps_per_rollout 64 --batch_size 128 --steps 5000 \
    --features 48 --attention axial --precision bfloat16 \
    --num_simulations 32 --depth 4 --num_candidates 16 \
    --num_chance_codes 8 --search_mode standard \
    --league_agent_mode host_sequential --resume"
```

Supported Modal GPU requests include `T4`, `L4`, `A10`, `L40S`, `A100-40GB`,
`A100-80GB`, `H100`, `H200`, and `B200`. Multi-GPU requests use syntax such as
`--gpu A100:2`; use these with `train_rl.py`, which can map across visible
devices. The league launcher remains single-device and rejects multi-GPU
requests.

The launcher is tuned for dedicated Modal GPUs:

- CUDA-enabled JAX is installed into a cached Modal Image; Modal supplies the
  host NVIDIA driver and CUDA Driver API.
- XLA preallocates 90% of GPU memory by default, reducing allocator overhead
  while retaining workspace headroom. Adjust with `--xla-memory-fraction`.
- Compiled JAX executables are cached under the run directory and reused by
  later containers with the same shapes and GPU-compatible executable.
- One retry is enabled for transient function failures. Since full checkpoints
  default to resume, a restarted container continues from the latest bundle.
- `nvidia-smi -L` is printed at startup; GPU utilization, memory, and power are
  available in Modal's function metrics.
- T4 requests reject `bfloat16`, because T4 lacks native BF16 tensor cores. Use
  `float32`; use BF16 on L4/L40S/A100/H100/H200/B200.

Each `--run-name` gets an isolated directory under `/data/runs/` in the Volume.
Single-policy checkpoints default to `checkpoints/model.params`. League
checkpoints and `league_stats.json` are written into the same persistent run
directory. The remote function has Modal's maximum 24-hour execution timeout;
use checkpoints and repeated detached runs for longer training.

Training stdout is unbuffered. For a detached run, stream live step output with:

```bash
uv run --extra modal modal app logs equilibre-training -f --timestamps
```

Open Modal's live application dashboard—including GPU utilization, memory, and
power metrics—with:

```bash
uv run --extra modal modal app dashboard equilibre-training
```

Set league `--log_interval 1` for feedback every outer step; larger values
reduce host synchronization and JSON writes during long throughput runs.

For this environment-heavy workload, increase `--cpu` alongside `--num_envs`.
If Modal reports low GPU utilization with saturated CPU, add CPU cores. If GPU
memory is nearly full, reduce environment count, simulations, beam widths, or
`--xla-memory-fraction`. Modal supports up to eight GPUs on most listed types,
but requests above two GPUs can have longer scheduling latency.

## 8. Checkpoints and league lifecycle

Both trainers write atomic, versioned full-state bundles under
`--checkpoint_dir` and retain the newest `--checkpoint_keep` bundles. Each
bundle contains:

```text
checkpoint_000000100/
├── train_state.msgpack   # parameters, optimizer state, optimizer step
├── runtime.msgpack       # environments, observations, carries, beliefs, RNG
├── config.json           # shape-critical training configuration
├── host_state.json       # host RNG state, including league opponent sampling
├── metadata.json         # schema and JAX/Flax/Python versions
└── league_stats.json     # league checkpoints only
```

`latest.json` is updated atomically only after the bundle is complete. Resume
is enabled by default and rejects incompatible board, network, search, rollout,
or topology settings. Use `--no-resume` for a fresh run. In multi-host training,
each process writes its own runtime shard below `process_NNNN/` while process
zero continues to write exported inference parameters to `--save_path`.

`--save_path` remains a parameters-only export intended for inference and model
distribution. Exact training continuation uses the full checkpoint bundle.

League training maintains a Main Agent, Main Exploiter, League Exploiter, and
immutable historical snapshots. PFSP samples opponents from the payoff matrix.
Checkpoints are stored in `checkpoints/`; Elo, ancestry, payoffs, and retirement
events are stored in `league_stats.json`. Old checkpoints with incompatible
parameter shapes are reported and skipped.

## 9. Important controls

| Option | Effect |
|---|---|
| `--num_envs` | Parallel games and the primary accelerator-utilization control. |
| `--steps_per_rollout` | Real trajectory length collected before updates. |
| `--batch_size` | Sequence minibatch size; cannot exceed rollout capacity. |
| `--features` | Recurrent latent width and a major memory/compute control. |
| `--attention` | `axial` for spatial mixing; `none` for maximum throughput. |
| `--precision` | Network compute type: `float32` or `bfloat16`. |
| `--num_candidates` | Composite legal root actions retained by Gumbel top-k. |
| `--num_simulations` | Standard rollout allocation per player and decision. |
| `--depth` | Learned dynamics transitions per rollout. |
| `--num_chance_codes` | Discrete stochastic outcomes learned by dynamics. |
| `--ppo_epochs` | Update passes; retained as a legacy CLI name. |
| `--distributed` | Initialize a multi-host JAX job; Cloud TPU metadata is auto-detected. |
| `--coordinator_address` | Manual multi-host coordinator `host:port`. |
| `--num_processes` | Manual number of TPU worker processes. |
| `--process_id` | Manual zero-based worker process ID. |
| `--trunk` | Compatibility flag; the recurrent trainer currently uses its fixed ConvGRU trunk. |
| `--ent_coef` | Compatibility flag; currently not added separately to the EfficientZero loss. |
| `--league_agent_mode` | `host_sequential` minimizes compiler RAM; `sequential` minimizes HBM inside one executable; `vectorized` favors high-memory GPU throughput. |
| `--main_self_play_prob` | Main Agent probability of direct current-policy self-play. |
| `--main_exploiter_prob` | Main Agent probability of training against active exploiters. |
| `--training_history_count` | Caps historical PFSP candidates per training draw. |
| `--checkpoint_dir` | Root directory for atomic full-state checkpoint bundles. |
| `--checkpoint_keep` | Number of versioned full checkpoints retained. |
| `--resume` / `--no-resume` | Restore the latest compatible bundle or start fresh. |

Changing board dimensions, features, attention mode, chance-code count, or
auxiliary-head structure changes parameter shapes and invalidates old
checkpoints.

## 10. Local CPU training

For a local correctness run:

```bash
PYTHONPATH=. uv run python train_rl.py \
  --height 8 --width 8 --mountains 10 --cities 4 \
  --num_envs 4 --steps_per_rollout 8 --batch_size 16 \
  --features 16 --attention none --precision float32 \
  --num_simulations 4 --depth 2 --steps 10
```

Apple Silicon currently uses JAX CPU unless a compatible experimental Metal
plugin is installed.

## 11. Dashboard and CLI reference

Structured `training_logs` entries include per-agent loss components, gradient,
parameter and update norms, chance/search/option entropy, value calibration,
search-value improvement, invalid and half-move rates, terminal frequency,
seat balance, and troop/territory advantage. League state additionally tracks
opponent exposure, paired-seat results, payoff coverage, generations, retirement
Elo, generation age, evaluated games, matches, and lifecycle reasons. Metrics
are reduced on-device and transferred only at `--log_interval`.

```bash
PYTHONPATH=. uv run python server.py
```

Open [http://localhost:8000](http://localhost:8000) for Elo standings, loss
curves, and duel history. Display every available training option with:

```bash
PYTHONPATH=. uv run python train_rl.py --help
PYTHONPATH=. uv run python train_league.py --help
```
