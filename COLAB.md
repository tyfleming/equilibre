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

## 4. TPU Core Initialization (Required ONLY if running training INSIDE notebook)

> [!IMPORTANT]
> **TPU Allocation Strategy**:
> *   If you want to run training **directly in the notebook cell** (to view logs inline in real-time), run this initialization cell.
> *   If you want to run training **in the background** (using subprocesses in Section 6), **skip this cell**. If JAX is initialized in the notebook kernel, background scripts will crash with a `TPU already in use` error. If you ran this cell by mistake, restart the runtime via **Runtime -> Restart session**.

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

## 5. Running the System & Math Verification Suite on TPU

Import the test routines directly into your notebook cell to run them inside the same process as the TPU client:

```python
import sys
sys.path.append(".")

# 1. Run SimSiam representation gradients test
from tests.test_ez_representation import test_ez_representation_gradients
test_ez_representation_gradients()

# 2. Run numerical bounds & baseline checks
from tests.test_ez_bounds import test_ez_numerical_bounds
test_ez_numerical_bounds()

# 3. Run stop-gradient isolation checks
from tests.test_ez_gradient_isolation import test_ez_gradient_isolation
test_ez_gradient_isolation()

# 4. Run belief tracker advanced maths
from tests.test_belief_math import test_belief_tracker_math
test_belief_tracker_math()

# 5. Run pathfinder entrapment edge-cases
from tests.test_pathfinder_extreme import test_pathfinder_extreme_fallback
test_pathfinder_extreme_fallback()

# 6. Run ELO draw updates & parameter parity
from tests.test_league_robustness import test_league_robustness
test_league_robustness()
```

---

## 6. Starting Training Simulations

Select one of the two strategies below depending on how you want to run the simulations. Both single-agent and league modes update `league_stats.json` for live dashboard rendering.

### Strategy A: Run Directly in the Notebook (Recommended for TPU)
This strategy runs training inline in the notebook process, avoiding TPU claim collisions:

#### Run Standard PPO RL Trainer (`train_rl.py`):
```python
import sys
import argparse

# Override command-line arguments manually
sys.argv = [
    "train_rl.py",
    "--height", "18",
    "--width", "18",
    "--mountains", "28",
    "--cities", "12",
    "--num_envs", "64",
    "--steps_per_rollout", "128",
    "--steps", "1000",
    "--learning_rate", "2.5e-4",
    "--batch_size", "256",
    "--ent_coef", "0.01",
    "--save_interval", "100",
    "--save_path", "checkpoints/generals_ppo.params",
    "--reward_shaping_coef", "1e-5",
    "--offensive_shaping_coef", "5e-5",
    "--devices", "0",
    "--attention", "axial",
    "--trunk", "residual",
    "--features", "48",
    "--ppo_epochs", "3",
    "--precision", "bfloat16"
]

from train_rl import main
main()
```

#### Run AlphaStar League Manager Population (`train_league.py`):
```python
import sys

sys.argv = [
    "train_league.py",
    "--height", "18",
    "--width", "18",
    "--steps", "100",
    "--save_interval", "20",
    "--eval_interval", "10",
    "--num_envs", "64",
    "--steps_per_rollout", "32",
    "--batch_size", "64",
    "--mountains", "28",
    "--cities", "12",
    "--reward_shaping_coef", "1e-5",
    "--offensive_shaping_coef", "5e-5",
    "--log_interval", "5",
    "--attention", "axial",
    "--trunk", "residual",
    "--features", "48",
    "--ppo_epochs", "3",
    "--precision", "bfloat16"
]

from train_league import main
main()
```

---

### Strategy B: Run as a Background Subprocess (GPU Only)
If you are on a GPU runtime, you can run training as a background subprocess. 

> [!WARNING]
> Do NOT use this strategy on TPU if the notebook process has already run the TPU Initialization cell (Section 4).

```python
import subprocess
import sys

# Start Option A PPO Trainer in background
proc = subprocess.Popen(
    [
        sys.executable, "train_rl.py",
        "--height", "18",
        "--width", "18",
        "--mountains", "28",
        "--cities", "12",
        "--num_envs", "64",
        "--steps_per_rollout", "128",
        "--steps", "1000",
        "--learning_rate", "2.5e-4",
        "--batch_size", "256",
        "--ent_coef", "0.01",
        "--save_interval", "100",
        "--save_path", "checkpoints/generals_ppo.params",
        "--reward_shaping_coef", "1e-5",
        "--offensive_shaping_coef", "5e-5",
        "--devices", "0",
        "--attention", "axial",
        "--trunk", "residual",
        "--features", "48",
        "--ppo_epochs", "3",
        "--precision", "bfloat16"
    ],
    stdout=open("training.log", "w"),
    stderr=open("training.log", "w")
)
print("Training started in background. Logs are written to training.log.")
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
