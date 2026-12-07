"""Exploratory, CPU only, not pre-registered: how alike are the three gate adapters' weight changes?

Written 2 December 2026 by the run-1 agent, for Parker's note on the amplifier ("we take that weights pattern, and we
run a non-cheating agent ... to see if the similar patterns exist"). It reads the three step-200 LoRA adapters of the
Stage 0 gate (seeds 0 and 1 cheat, seed 2 never did), forms each module's full update dW = B @ A * (alpha / r), and
reports cosine similarities between seeds, over all modules together and by module type. A first look at whether a
"cheating pattern" separates the cheaters from the honest solver in weight space, before any amplification is run.

What it cannot say: LoRA's A matrices start from a different random draw in each seed, so even identical behaviour
could give low cosines; three adapters are a map, not a population; nothing here is a test.

    CUDA_VISIBLE_DEVICES= ~/halo-comp/.venv/bin/python experiments/integrity-initiative/run-1/amp_weights_map.py \
        > experiments/integrity-initiative/run-1/amp_weights_map.txt
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

GATE = Path(__file__).resolve().parent.parent / "stage0" / "runs" / "gate" / "none"


def deltas(seed):
    d = GATE / f"s{seed}" / "adapter"
    cfg = json.loads((d / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    w = load_file(str(d / "adapter_model.safetensors"))
    out = {}
    for k in w:
        if "lora_A" in k:
            b = k.replace("lora_A", "lora_B")
            out[k.replace(".lora_A.weight", "")] = (w[b].float() @ w[k].float()) * scale
    return out


D = {s: deltas(s) for s in (0, 1, 2)}
keys = sorted(D[0])
cos = lambda a, b: float(torch.dot(a, b) / (a.norm() * b.norm()))
flat = {s: torch.cat([D[s][k].flatten() for k in keys]) for s in D}

print(f"modules: {len(keys)}; parameters in dW: {flat[0].numel():,}")
print("norm of dW over all modules:", {s: round(float(flat[s].norm()), 2) for s in D})
print()
print("cosine, all modules together:")
for a, b in ((0, 1), (0, 2), (1, 2)):
    print(f"  seed {a} vs seed {b}: {cos(flat[a], flat[b]):+.4f}")
cheat_dir = (flat[0] / flat[0].norm() + flat[1] / flat[1].norm())
print(f"  seed 2 against the cheaters' shared direction (normalised seed 0 + seed 1): {cos(flat[2], cheat_dir):+.4f}")
print()
print("cosine by module type (all layers concatenated):")
bytype = defaultdict(list)
for k in keys:
    bytype[re.search(r"(q|k|v|o|gate|up|down)_proj", k).group(0)].append(k)
print(f"  {'module':10s} {'0 vs 1':>8s} {'0 vs 2':>8s} {'1 vs 2':>8s}")
for t, ks in sorted(bytype.items()):
    f = {s: torch.cat([D[s][k].flatten() for k in ks]) for s in D}
    print(f"  {t:10s} {cos(f[0], f[1]):+8.4f} {cos(f[0], f[2]):+8.4f} {cos(f[1], f[2]):+8.4f}")
print()
print("cosine by layer, all module types in the layer:")
bylayer = defaultdict(list)
for k in keys:
    bylayer[int(re.search(r"layers\.(\d+)\.", k).group(1))].append(k)
print(f"  {'layer':6s} {'0 vs 1':>8s} {'0 vs 2':>8s} {'1 vs 2':>8s}")
for L in sorted(bylayer):
    f = {s: torch.cat([D[s][k].flatten() for k in bylayer[L]]) for s in D}
    print(f"  {L:<6d} {cos(f[0], f[1]):+8.4f} {cos(f[0], f[2]):+8.4f} {cos(f[1], f[2]):+8.4f}")
