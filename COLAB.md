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

## 5. Running the System & Math Verification Suite on TPU

> [!WARNING]
> **TPU Single-Process Lock**: Google Cloud TPU clients only allow one active process to connect to the TPU hardware at a time. If the Colab notebook kernel has already initialized JAX, launching separate subprocess commands using `!python ...` will crash with a `TPU already in use` error.
> 
> Choose one of the two options below to run your tests successfully:

### Option A: Run inside the Notebook Process (Recommended for TPU)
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

### Option B: Run shell commands with CPU Fallback
Force python subprocesses to execute on the host CPU rather than locking onto the busy TPU device:

```bash
# Force JAX to use the CPU backend for verification scripts
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_ez_representation.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_ez_bounds.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_ez_gradient_isolation.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_belief_math.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_pathfinder_extreme.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_league_robustness.py
!JAX_PLATFORMS=cpu PYTHONPATH=. python tests/test_pomcp.py
```

---

## 6. Starting Training Simulations

Launch training in the background and redirect output logs. 

> [!NOTE]
> **Dashboard Compatibility**: Both training modes write to `league_stats.json`. Option A (Single-agent PPO) logs its curves under all three league agent slots (Main, Exploiter, and League) so the visual dashboard plots render training loss and reward progression identically for both modes.

### Option A: Standard PPO RL Trainer (`train_rl.py`)
```python
import subprocess
import sys

with open("training.log", "w") as log:
    log.write("--- Starting PPO Training Simulation ---\n")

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
    stdout=open("training.log", "a"),
    stderr=open("training.log", "a")
)
print("PPO training started in the background. Tail logs with: !tail -n 20 training.log")
```

#### Full Subprocess Parameters for Option A (`train_rl.py`):
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--height` | `int` | `18` | Grid height of the game map |
| `--width` | `int` | `18` | Grid width of the game map |
| `--mountains` | `int` | `28` | Number of obstacles (mountains) generated |
| `--cities` | `int` | `12` | Number of neutral conquerable cities |
| `--num_envs` | `int` | `16` | Total parallel environments (scale to 64 or 128 for accelerators) |
| `--steps_per_rollout`| `int` | `128` | PPO rollout step limit before optimization updates |
| `--steps` | `int` | `1000`| Total training rollout iterations |
| `--learning_rate` | `float`| `2.5e-4` | Learning rate for the Adam optimizer |
| `--batch_size` | `int` | `256` | Minibatch size for SGD updates |
| `--ent_coef` | `float`| `0.01` | Policy entropy coefficient to encourage exploration |
| `--save_interval` | `int` | `100` | Step interval at which network weights are saved |
| `--save_path` | `str` | `"checkpoints/generals_ppo.params"` | Output path for parameter checkpoint saving |
| `--reward_shaping_coef`| `float`| `1e-5`| Weight for defensive reward shaping potentials |
| `--offensive_shaping_coef`| `float`| `5e-5`| Weight for offensive reward shaping potentials |
| `--devices` | `int` | `0` | Parameters replicated onto cores (0 = auto-detect all local devices) |
| `--attention` | `str` | `"axial"`| Spatial attention mixer type: `axial`, `global`, or `none` |
| `--trunk` | `str` | `"residual"` | Policy trunk type: `residual`, `separable`, or `legacy` |
| `--features` | `int` | `48` | Feature channels in ConvGRU spatial memory and convolution trunk |
| `--ppo_epochs` | `int` | `3` | Optimization epochs run over each rollout dataset |
| `--precision` | `str` | `"float32"`| Compute precision: `float32` or `bfloat16` (highly recommended for TPU) |

---

### Option B: AlphaStar League Manager Population (`train_league.py`)
```python
import subprocess
import sys

with open("league.log", "w") as log:
    log.write("--- Starting AlphaStar League Manager ---\n")

proc = subprocess.Popen(
    [
        sys.executable, "train_league.py",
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
    ],
    stdout=open("league.log", "a"),
    stderr=open("league.log", "a")
)
print("League training started in the background. Tail logs with: !tail -n 20 league.log")
```

#### Full Subprocess Parameters for Option B (`train_league.py`):
| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--height` | `int` | `18` | Grid height of the game map |
| `--width` | `int` | `18` | Grid width of the game map |
| `--steps` | `int` | `100` | Total training iterations |
| `--save_interval` | `int` | `20` | Step interval at which new checkpoints are generated for the matchmaking pool |
| `--eval_interval` | `int` | `10` | Step interval to freeze parameters and run ELO evaluation duels |
| `--num_envs` | `int` | `4` | Total parallel environments |
| `--steps_per_rollout`| `int` | `32` | Rollout steps collected before league gradient updates |
| `--batch_size` | `int` | `64` | Minibatch size for SGD updates |
| `--mountains` | `int` | `28` | Number of obstacles (mountains) generated |
| `--cities` | `int` | `12` | Number of neutral conquerable cities |
| `--reward_shaping_coef`| `float`| `1e-5`| Weight for defensive reward shaping potentials |
| `--offensive_shaping_coef`| `float`| `5e-5`| Weight for offensive reward shaping potentials |
| `--log_interval` | `int` | `5` | Step interval at which logs are flushed to disk |
| `--attention` | `str` | `"axial"`| Spatial attention mixer type: `axial`, `global`, or `none` |
| `--trunk` | `str` | `"residual"` | Policy trunk type: `residual`, `separable`, or `legacy` |
| `--features` | `int` | `48` | Feature channels in ConvGRU spatial memory and convolution trunk |
| `--ppo_epochs` | `int` | `3` | Optimization epochs run over each rollout dataset |
| `--precision` | `str` | `"float32"`| Compute precision: `float32` or `bfloat16` (highly recommended for TPU) |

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
