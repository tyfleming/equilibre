# Equilibre: JAX-Native Generals.io RL Environment

This repository contains a high-performance, JAX-native implementation of the game **Generals.io**, optimized for Reinforcement Learning (RL) and Multi-Agent Reinforcement Learning (MARL) agent training.

---

## Features
*   **BSV-EZ Hybrid Architecture**: Integrates a **Belief Tracker** particle sampler (for imperfect information fog-of-war) with **EfficientZero representation consistency** (using SimSiam cosine projection matching) and **Value Prefix step reward predictions**.
*   **Vectorized POMCP Option Search**: Plans over macro-actions (options) using double-nested `jax.vmap` mapping over both environment and particle axes.
*   **XLA JIT Compilation**: The entire game engine logic, belief trackers, pathfinders, and training step loops are compiled into native machine code.
*   **Hardware Acceleration**: Built-in support for **macOS MPS**, **NVIDIA CUDA (GPUs)**, and **Google Cloud TPUs**.
*   **AlphaStar-Style League Trainer**: Multi-agent population trainer with Main Agent, Main Exploiter, and League Exploiter configurations.
*   **Live Web Dashboard**: Monitor ELO standing progression, training loss curves, and duel histories in real-time.

---

## 1. Running the Verification Test Suite

We provide a comprehensive verification suite to check advanced mathematical conservation, gradient isolation, pathfinder fallbacks, and league state consistency.

Run all tests directly with `uv`:

```bash
# 1. Verify representation gradients (checks that representation and dynamics backpropagate)
PYTHONPATH=. uv run python tests/test_ez_representation.py

# 2. Verify loss limits & random baseline math (checks policy loss matches log(N) baseline)
PYTHONPATH=. uv run python tests/test_ez_bounds.py

# 3. Verify SimSiam stop-gradient isolation (checks for zero gradient leakage in target branch)
PYTHONPATH=. uv run python tests/test_ez_gradient_isolation.py

# 4. Verify belief tracker probability mass conservation & collapse
PYTHONPATH=. uv run python tests/test_belief_math.py

# 5. Verify pathfinder entrapment fallbacks & tie-breaking
PYTHONPATH=. uv run python tests/test_pathfinder_extreme.py

# 6. Verify league draw ELO updates & checkpoint restoration consistency
PYTHONPATH=. uv run python tests/test_league_robustness.py

# 7. Run general POMCP search tests
PYTHONPATH=. uv run python tests/test_pomcp.py
```

---

## 2. Launching RL Training Simulations

Launch rollouts, duels, and parameter updates directly on your GPU/TPU accelerator:

### A. Single Agent Training
For one policy trained across all local accelerator devices:
```bash
PYTHONPATH=. uv run python train_rl.py --num_envs 64 --batch_size 256 --features 16
```

### B. AlphaStar League Training
To launch multi-agent population training across three active branches:
```bash
PYTHONPATH=. uv run python train_league.py --steps 5000 --height 18 --width 18 --num_envs 16
```

### Key Training Options:
*   `--num_envs`: The global environment count (scales to 64 or 128 for high occupancy).
*   `--precision bfloat16`: Runs the network in reduced precision on TPU and GPUs with efficient BF16 support.
*   `--attention axial`: Uses row/column axial attention (default). Set to `global` for the original mixer or `none` for convolution-only policies.

---

## 3. Exposing the Live Web Dashboard
Monitor ELO standing progression and training loss curves:

### A. Run Locally
1. Start the FastAPI dashboard server:
   ```bash
   uv run python server.py
   ```
2. Open your web browser and navigate to:
   👉 **`http://localhost:8000`**

### B. Run on Google Colab (Remote VM)
1. Install localtunnel in Colab:
   ```bash
   !npm install -g localtunnel
   ```
2. Run this python block in a notebook cell:
   ```python
   import threading
   import uvicorn
   import nest_asyncio
   from server import app

   nest_asyncio.apply()
   threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000), daemon=True).start()
   
   import urllib.request
   colab_ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()
   print(f"Colab VM IP (tunnel password): {colab_ip}")
   !lt --port 8000
   ```
3. Click the generated `.loca.lt` link and input the printed Colab VM IP to open your dashboard!
