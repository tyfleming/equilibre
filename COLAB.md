# Running Generals.io MARL in Google Colab (GPU / TPU)

Because our entire environment and PPO training loop is built in pure JAX, you can run the exact same codebase on Google Colab's hardware accelerators (GPU or TPU) with **zero code modifications**.

This guide outlines the runtime configuration, environment setup, and how to expose the real-time Web Dashboard from your Colab VM.

---

## 1. Selecting the Runtime in Colab
1. Open Google Colab.
2. In the top menu, go to **Runtime** -> **Change runtime type**.
3. Choose your accelerator:
   * **GPU**: Select **T4 GPU** or **A100 GPU**.
   * **TPU**: Select **TPU v2** (Google Colab TPU v2 runtime).

---

## 2. Environment Setup (Colab Notebook Cell 1)

Execute the following cell to install JAX dependencies. Colab pre-installs standard JAX, but running this guarantees optimal libraries and adds the tunneling package (`localtunnel`) to view the live dashboard:

```bash
# 1. Install project dependencies
!pip install flax optax chex fastapi uvicorn uvicorn[standard] nest-asyncio

# 2. Install localtunnel to expose the dashboard
!npm install -g localtunnel
```

---

## 2b. Cloning the Private Repository Securely

Since your repository `tyrellto/equilibre` is private, you must authenticate to clone it. We recommend using **Colab Secrets** (the key icon in the left sidebar) to avoid exposing your GitHub Personal Access Token (PAT) in the notebook:

### Option A: Using Colab Secrets (Recommended)
1. Generate a classic GitHub Personal Access Token (PAT) with `repo` scope.
2. In Colab, click the **Secrets (Key)** icon in the left sidebar.
3. Add a new secret:
   * Name: `GITHUB_TOKEN`
   * Value: `your_personal_access_token`
4. Toggle the switch to **grant notebook access** to this secret.
5. Execute this cell to clone and switch directories:

```python
from google.colab import userdata
import os

token = userdata.get('GITHUB_TOKEN')
!git clone https://{token}@github.com/tyrellto/equilibre.git
%cd equilibre
```

### Option B: Direct Clone (Manual URL)
If you do not want to use Secrets, you can pass your token directly:

```bash
!git clone https://your_personal_access_token@github.com/tyrellto/equilibre.git
%cd equilibre
```

---

## 3. TPU Initialization (Only needed if using TPU runtime)

If you selected the **TPU** runtime, execute this block at the very start of your notebook. JAX will connect to the Colab TPU cluster and register TPU cores as default devices:

```python
import jax

try:
    import jax.tools.colab_tpu
    jax.tools.colab_tpu.setup_tpu()
    print("TPU Initialization Complete!")
except Exception as e:
    print("Not running on Colab TPU, defaulting to JAX auto-discovery.")

print(f"JAX Default Device: {jax.devices()[0]}")
# Should output: TPU or GPU (cuda/mps) depending on your runtime selection
```

---

## 4. Starting League Training (Colab Notebook Cell 3)

We start the training script in the background and redirect all stdout and stderr output to a log file (`league_training.log`). We use `sys.executable` to ensure the process runs on the exact same Python interpreter kernel:

```python
# Run training in background and redirect output to a log file
import subprocess
import sys

# Ensure log file is opened and flushed correctly
with open("league_training.log", "w") as log_file:
    log_file.write("--- Initializing training background process ---\n")

# Open in append mode for the subprocess
log_file = open("league_training.log", "a")

try:
    training_proc = subprocess.Popen(
        [sys.executable, "train_league.py", "--steps", "5000", "--height", "15", "--width", "15", "--num_envs", "128"],
        stdout=log_file,
        stderr=log_file,
        text=True
    )
    print("League training started in background. Logs are written to league_training.log.")
except Exception as e:
    print(f"✗ Failed to start background training: {str(e)}")
```

---

## 4b. Verifying Training Status & Logs

To check if the background training process is running correctly or if it crashed on startup, execute this cell:

```python
import time

# Wait 3 seconds to let compilation/startup finish
time.sleep(3)

exit_code = training_proc.poll()
if exit_code is None:
    print("✓ League training is running successfully in the background!")
else:
    print(f"✗ League training crashed. Exit code: {exit_code}")
    print("--- Start of Crash Logs ---")
    with open("league_training.log", "r") as f:
        print(f.read())
```

To tail the logs dynamically and see the live ELO and Loss steps, run this:

```bash
!tail -n 20 league_training.log
```

---

## 5. Exposing the live Dashboard (Colab Notebook Cell 4)

Since Colab runs on a remote VM, you cannot access `http://localhost:8000` directly. Instead, we run our FastAPI server in a background thread and tunnel it using `localtunnel`:

```python
import threading
import uvicorn
import nest_asyncio
from server import app

# 1. Allow nested event loops in Colab
nest_asyncio.apply()

# 2. Run FastAPI server in a background thread
def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000)

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()
print("Dashboard backend started on port 8000.")

# 3. Expose port 8000 to a public URL via localtunnel
import getpass
import urllib.request
# Get Colab VM external IP (needed by localtunnel for authorization)
colab_ip = urllib.request.urlopen('https://ipv4.icanhazip.com').read().decode('utf8').strip()
print(f"Your Colab VM password/IP is: {colab_ip}")

# Start localtunnel
!lt --port 8000
# Click the link generated by localtunnel and paste the Colab VM IP above to view the dashboard live!
```
