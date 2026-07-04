# Equilibre: JAX-Native Generals.io RL Environment

This repository contains a high-performance, JAX-native implementation of the game **Generals.io**, optimized for Reinforcement Learning (RL) and Multi-Agent Reinforcement Learning (MARL) agent training.

## Features
*   **XLA JIT Compilation**: The entire game engine logic is written in pure JAX (`jax.numpy`, `jax.lax`), allowing it to be compiled into high-speed machine code.
*   **Hardware Acceleration**: Native support for **macOS MPS (Metal)**, **NVIDIA CUDA**, and **Google Cloud TPUs**.
*   **Vectorization (`jax.vmap`)**: Simulate thousands of environments in parallel on a single accelerator device, scaling to millions of steps per second (SPS).
*   **Action Masking**: Out-of-the-box action mask support (`(H, W, 4, 2)`) to exclude invalid moves.
*   **Gymnasium Wrappers**: Easy integration with standard RL frameworks.
*   **Pygame Visualization**: A built-in renderer to watch bots and agents play.
*   **AlphaStar-Style League Trainer**: Multi-agent population trainer with Main Agent, Main Exploiter, and League Exploiter configurations.

---

## 1. Running the Benchmark
Measure the performance on your machine (compilation time, single-env SPS, and vectorized SPS):
```bash
uv run python -m tests.test_env --benchmark
```

---

## 2. Visualizing Bot Matches
Watch two rule-based bots play against each other locally using pygame:
```bash
uv run python -m tests.test_env --render
```

---

## 3. Starting AlphaStar League Training
Launch the parallel population training loop. It will run rollouts, duels, and parameter updates directly on your GPU/TPU accelerator:
```bash
PYTHONPATH=. uv run python train_league.py --steps 5000 --height 18 --width 18 --num_envs 16
```

For one policy trained across all local GPU/TPU devices, use `train_rl.py`.
`--num_envs` is the global environment count and must divide evenly across
devices; gradients are averaged across replicas before every optimizer update:

```bash
PYTHONPATH=. uv run python train_rl.py --devices 0 --num_envs 128 --batch_size 512
```

Use `--devices 1` for a single accelerator. Larger environment and minibatch
counts generally improve accelerator occupancy, subject to device memory.
The default axial attention has global board reach at substantially lower cost
than full spatial attention. Use `--attention global` for the original mixer or
`--attention none` for maximum throughput and convolution-only policies.
The default convolution trunk uses fused dilated residual blocks. The optional
`--trunk separable` mode reduces FLOPs but should be benchmarked on the target
accelerator because small depthwise kernels can have higher launch overhead.
Set both shaping coefficients to zero to compile reward-potential calculations
out of the rollout when maximum simulator throughput is more important than
shaped rewards. League training vectorizes its three active policies together.
On TPU and GPUs with efficient BF16 support, `--precision bfloat16` runs the
network in reduced precision while retaining float32 PPO ratios, values, and
entropy calculations.
For older checkpoints, use their original width with
`--trunk legacy --features 64 --attention global`.

---

## 4. Exposing the Live Web Dashboard
Monitor ELO standing progression, training loss curves, and duel histories in real-time on a personalized, WandB-style metrics board:

### A. Run Locally
1. Start the FastAPI dashboard server:
   ```bash
   uv run python server.py
   ```
2. Open your web browser and navigate to:
   👉 **`http://localhost:8000`**

### B. Run on Google Colab (Remote VM)
Because Google Colab runs on a remote server, you cannot access port 8000 directly. Instead, run the server in a background thread and expose it via a public secure tunnel:

1. Install localtunnel in Colab:
   ```bash
   !npm install -g localtunnel
   ```
2. Run this python block in a notebook cell to start the server and expose the URL:
   ```python
   import threading
   import uvicorn
   import nest_asyncio
   from server import app

   nest_asyncio.apply()
   
   # Start server
   threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000), daemon=True).start()
   
   # Start tunnel
   import urllib.request
   colab_ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()
   print(f"Colab VM IP (tunnel password): {colab_ip}")
   !lt --port 8000
   ```
3. Click the generated `.loca.lt` link and input the printed Colab VM IP to open your dashboard!
