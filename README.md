# Equilibre: JAX-Native Generals.io RL Environment

This repository contains a high-performance, JAX-native implementation of the game **Generals.io**, optimized for Reinforcement Learning (RL) and Multi-Agent Reinforcement Learning (MARL) agent training.

## Features
*   **XLA JIT Compilation**: The entire game engine logic is written in pure JAX (`jax.numpy`, `jax.lax`), allowing it to be compiled into high-speed machine code.
*   **Hardware Acceleration**: Native support for **macOS MPS (Metal)**, **NVIDIA CUDA**, and **Google Cloud TPUs**.
*   **Vectorization (`jax.vmap`)**: Simulate thousands of environments in parallel on a single accelerator device, scaling to millions of steps per second (SPS).
*   **Action Masking**: Out-of-the-box action mask support (`(H, W, 4, 2)`) to exclude invalid moves.
*   **Gymnasium & PettingZoo Wrappers**: Easy integration with popular RL frameworks (e.g., Stable-Baselines3, CleanRL, Ray).
*   **Pygame Visualization**: A built-in renderer to watch bots and agents play.

## Running the Benchmark
Measure the performance on your machine (compilation time, single-env SPS, and vectorized SPS):
```bash
uv run python -m tests.test_env --benchmark
```

## Visualizing Bot matches
Watch two rule-based bots play against each other:
```bash
uv run python -m tests.test_env --render
```
