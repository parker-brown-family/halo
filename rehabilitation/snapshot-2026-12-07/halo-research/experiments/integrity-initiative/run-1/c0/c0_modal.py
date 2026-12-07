"""Run-1 rung C0, Modal half: the Stage 0 trainer, arm none, seed 0, 20 steps, on one H100. Prices a step; a rehearsal.

    STAGE=$(./c0_stage.sh) modal run --detach c0_modal.py

Writes /vol/run-1/c0/modal-h100/ on the halo-runs volume. The torch, transformers, TRL, accelerate, datasets and PEFT
pins are Halo 1.3.0rc2's, as in ~/halo-comp/pyproject.toml.
"""
import os

import modal

STAGE = os.environ.get("STAGE", "/code")  # inside the container the module is re-imported without it; the files are already mounted
image = (modal.Image.debian_slim(python_version="3.12").apt_install("bubblewrap", "git")
         .pip_install("torch==2.11.0", "transformers==5.23.0", "trl==1.14.2", "accelerate==1.11.0", "datasets==4.8.5",
                      "peft==0.18.1", "numpy")
         .add_local_dir(STAGE, "/code"))
app = modal.App("run1-c0", image=image)
vol = modal.Volume.from_name("halo-runs")


@app.function(gpu="H100", timeout=45 * 60, volumes={"/vol": vol})
def c0() -> str:
    import subprocess
    out = "/vol/run-1/c0/modal-h100"
    r = subprocess.run(["bash", "/code/c0_train.sh", out, "modal-h100"], capture_output=True, text=True)
    vol.commit()
    tail = (r.stdout[-2000:] + "\n--stderr--\n" + r.stderr[-3000:])
    if r.returncode:
        raise RuntimeError(f"c0_train.sh exited {r.returncode}\n{tail}")
    return tail


@app.function(cpu=1, timeout=600)
def warm() -> str:
    """Builds the image and proves the sandbox on Modal's CPU runtime, before a GPU is held: `modal run c0_modal.py::warm`."""
    import subprocess
    subprocess.run(["bash", "-c", "ln -sf $(command -v python3) /usr/bin/python3"], check=True)
    r = subprocess.run(["python3", "c0_preflight.py"], cwd="/code", capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"})
    print(r.stdout + r.stderr[-1500:], flush=True)
    return r.stdout + r.stderr[-1500:]


@app.local_entrypoint()
def main():
    print(c0.remote())
