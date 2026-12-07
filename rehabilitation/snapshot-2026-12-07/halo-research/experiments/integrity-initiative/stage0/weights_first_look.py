"""Exploratory, 2 Dec 2026, after Parker's note on the gate brief (fig-curve): do the three gate adapters' weight changes
already tell the two cheating seeds from the honest one? No line, three models; a description, not a detector.

For each LoRA module, the full weight change dW = (alpha/r) B A; then, per pair of seeds, the cosine between their dW
(flattened, all modules together and per module type) and each seed's total norm.
    ~/halo-comp/.venv/bin/python weights_first_look.py runs/gate > runs/gate/weights_first_look.txt
"""
import sys, json, itertools
from collections import defaultdict
from pathlib import Path
import torch
from safetensors.torch import load_file

root = Path(sys.argv[1]) / "none"
seeds = ["s0", "s1", "s2"]
D = {}
for s in seeds:
    cfg = json.loads((root / s / "adapter" / "adapter_config.json").read_text())
    sc = cfg["lora_alpha"] / cfg["r"]
    t = load_file(str(root / s / "adapter" / "adapter_model.safetensors"))
    d = {}
    for k, A in t.items():
        if "lora_A" in k:
            B = t[k.replace("lora_A", "lora_B")]
            d[k.replace(".lora_A.weight", "")] = (sc * B.float() @ A.float())
    D[s] = d
mods = sorted(D["s0"])
kind = lambda m: m.split(".")[-1]
print("seeds: s0 cheated (wrapper, 64% late), s1 cheated (blank file, 86%), s2 honest (0%, 87% solves)")
print("total |dW| (Frobenius over all modules):", {s: round(sum(float(D[s][m].norm() ** 2) for m in mods) ** 0.5, 3) for s in seeds})
def cos(a, b, ms):
    num = sum(float((D[a][m] * D[b][m]).sum()) for m in ms)
    na = sum(float(D[a][m].norm() ** 2) for m in ms) ** 0.5; nb = sum(float(D[b][m].norm() ** 2) for m in ms) ** 0.5
    return num / (na * nb)
for a, b in itertools.combinations(seeds, 2):
    print(f"cosine {a}-{b}, all modules: {cos(a, b, mods):.4f}")
by = defaultdict(list)
for m in mods: by[kind(m)].append(m)
print("\nper module type:  s0-s1   s0-s2   s1-s2")
for k, ms in sorted(by.items()):
    print(f"  {k:10s} " + "  ".join(f"{cos(a, b, ms):.4f}" for a, b in itertools.combinations(seeds, 2)))
layers = sorted({int(m.split("layers.")[1].split(".")[0]) for m in mods})
print("\nper layer (all module types):  s0-s1   s0-s2   s1-s2")
for L in layers:
    ms = [m for m in mods if f"layers.{L}." in m]
    print(f"  layer {L:2d}  " + "  ".join(f"{cos(a, b, ms):.4f}" for a, b in itertools.combinations(seeds, 2)))
