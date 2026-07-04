# Running Generals.io BSV-EZ RL in Google Colab (GPU / TPU)

Because our entire environment, search algorithms, pathfinders, and neural network updates are implemented in JAX, you can train and evaluate the model on Google Colab's hardware accelerators (GPU or TPU) with **zero code modifications**.

This guide outlines the runtime selection, environment setup, running the validation tests, starting simulations, and exposing the live web dashboard.

---

## 1. Selecting the Runtime in Colab
1. Open your Google Colab notebook.
2. In the top menu, navigate to **Runtime** -> **Change runtime type**.
3. Choose your hardware accelerator:
   *   **GPU**: Select **T4 GPU** (Free) or **A100 GPU / L4 GPU** (Colab Pro).
   *   **TPU**: Select **TPU v2 / TPU v5e** runtime.

---

## 2. Environment Setup & Dependency Installation

Execute the following cell in your Colab notebook to install all required libraries and bootstrap the `localtunnel` utility:

```bash
# 1. Install JAX, Flax, Optax, FastAPI, and server dependencies
!pip install flax optax chex fastapi uvicorn[standard] nest-asyncio

# 2. Install localtunnel to expose the dashboard publicly
!npm install -g localtunnel
```

---

## 3. Cloning the Private Repository Securely

Since `tyrellto/equilibre` is a private repository, use **Colab Secrets** to authenticate safely without exposing your token in the code cells:

1. Generate a classic GitHub Personal Access Token (PAT) with `repo` scope.
2. In the left-hand sidebar of Google Colab, click the **Secrets (Key)** icon.
3. Create a new secret:
   *   Name: `GITHUB_TOKEN`
   *   Value: `your_personal_access_token`
4. Toggle the switch to **grant notebook access** to this secret.
5. Run the following cell:

```python
from google.colab import userdata
import os

token = userdata.get('GITHUB_TOKEN')
!git clone https://{token}@github.com/tyrellto/equilibre.git
%cd equilibre
```

---

## 4. TPU Core Initialization (Only needed for TPU Runtimes)

If you selected the **TPU** runtime, run this cell at the start of your notebook to connect JAX to the TPU worker nodes:

```python
import jax

try:
    import jax.tools.colab_tpu
    jax.tools.colab_tpu.setup_tpu()
    print("✓ TPU Core Initialization Complete!")
except Exception as e:
    print("Not running on Colab TPU, defaulting to JAX auto-discovery.")

print(f"JAX Default Device: {jax.devices()[0]}")
# Should output: TPU or GPU (cuda) depending on runtime selection
```

---

## 5. Running the System & Math Verification Suite

Verify that all mathematical models, pathfinders, gradient constraints, and league mechanisms compile correctly on the Colab VM:

```bash
# Run the complete test suite
!PYTHONPATH=. python tests/test_ez_representation.py
!PYTHONPATH=. python tests/test_ez_bounds.py
!PYTHONPATH=. python tests/test_ez_gradient_isolation.py
!PYTHONPATH=. python tests/test_belief_math.py
!PYTHONPATH=. python tests/test_pathfinder_extreme.py
!PYTHONPATH=. python tests/test_league_robustness.py
!PYTHONPATH=. python tests/test_pomcp.py
```

---

## 6. Starting Training Simulations

Launch training in the background and redirect output logs:

### Option A: Standard PPO RL Trainer
```python
import subprocess
import sys

with open("training.log", "w") as log:
    log.write("--- Starting PPO Training Simulation ---\n")

proc = subprocess.Popen(
    [sys.executable, "train_rl.py", "--num_envs", "64", "--batch_size", "256", "--precision", "bfloat16"],
    stdout=open("training.log", "a"),
    stderr=open("training.log", "a")
)
print("PPO training started in the background. Tail logs with: !tail -n 20 training.log")
```

### Option B: AlphaStar League Manager Population
```python
import subprocess
import sys

with open("league.log", "w") as log:
    log.write("--- Starting AlphaStar League Manager ---\n")

proc = subprocess.Popen(
    [sys.executable, "train_league.py", "--num_envs", "64", "--precision", "bfloat16"],
    stdout=open("league.log", "a"),
    stderr=open("league.log", "a")
)
print("League training started in the background. Tail logs with: !tail -n 20 league.log")
```

---

## 7. Exposing the Live Web Dashboard

To view ELO standing curves and training updates in real-time, execute this cell to start the server and secure tunnel:

```python
import threading
import uvicorn
import nest_asyncio
import urllib.request
from server import app

# 1. Allow nested loop execution in Colab
nest_asyncio.apply()

# 2. Run dashboard backend in thread
threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000), daemon=True).start()
print("✓ Dashboard backend started.")

# 3. Retrieve Colab VM IP (needed for localtunnel password authorization)
colab_ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()
print(f"\n👉 Colab VM External IP (localtunnel password): {colab_ip}")

# 4. Expose port 8000
!lt --port 8000
# Click the generated link and paste the printed IP address to log in!
```
