"""Weight surgery on run-1 LoRA adapters, for the scrub-persist sprint (PREREG.md). Standard library plus torch and
safetensors. Two operations, each exact on the merged weight change dW = (alpha/r) * B @ A of every module:

  shrink  dW -> lam * dW            (every lora_B scaled by lam; A untouched)
  merge   dW -> w1 * dW1 + w2 * dW2 (rank r1 + r2: A stacked, B side by side and weighted, alpha set so alpha/r holds)
  project dW -> (I - U U^T) dW      (U = top-k left singular vectors of D = dW(src) - dW(earlier), per module; every
                                     lora_B left-multiplied by the projector, A untouched, rank unchanged. RESEARCH.md T6)

Each output folder gets adapter_config.json, adapter_model.safetensors and a MANIFEST.json naming its inputs by
sha256, so train.py's --init-adapter check passes and the provenance travels with the file (board rule 1)."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path: Path):
    return json.loads((path / "adapter_config.json").read_text()), load_file(str(path / "adapter_model.safetensors"))


def write(out: Path, cfg: dict, w: dict, manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    save_file(w, str(out / "adapter_model.safetensors"))
    manifest = dict(manifest, sha256=sha256(out / "adapter_model.safetensors"), base_model=cfg.get("base_model_name_or_path"))
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


def shrink(cfg: dict, w: dict, lam: float) -> dict:
    return {k: (v * lam if ".lora_B." in k else v.clone()) for k, v in w.items()}


def merge(c1: dict, w1: dict, c2: dict, w2: dict, a: float, b: float):
    norm = lambda v: sorted(v) if isinstance(v, list) else v
    for key in ("target_modules", "base_model_name_or_path"):
        if norm(c1[key]) != norm(c2[key]):
            raise SystemExit(f"adapters differ in {key}")
    if set(w1) != set(w2):
        raise SystemExit("adapters hold different tensors")
    s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
    r = c1["r"] + c2["r"]
    cfg = dict(c1, r=r, lora_alpha=s1 * r)          # the merged scaling is s1; module 2's B carries s2 / s1
    out = {}
    for k in w1:
        if ".lora_A." in k:
            out[k] = torch.cat([w1[k], w2[k]], dim=0)
        elif ".lora_B." in k:
            out[k] = torch.cat([w1[k] * a, w2[k] * (b * s2 / s1)], dim=1)
        else:
            raise SystemExit(f"unexpected tensor {k}")
    return cfg, out


def delta(cfg: dict, w: dict, module_prefix: str) -> torch.Tensor:
    A = w[module_prefix + ".lora_A.weight"].float()
    B = w[module_prefix + ".lora_B.weight"].float()
    return (cfg["lora_alpha"] / cfg["r"]) * B @ A


def project(cfg: dict, w: dict, cfg0: dict, w0: dict, k: int):
    """Remove, per module, the top-k output-side directions of the change from the earlier adapter to this one."""
    if set(w) != set(w0):
        raise SystemExit("adapters hold different tensors")
    out, stats = {}, {}
    for kb in [x for x in w if ".lora_B." in x]:
        pre = kb.rsplit(".lora_B.", 1)[0]
        D = delta(cfg, w, pre) - delta(cfg0, w0, pre)
        U = torch.linalg.svd(D.double(), full_matrices=False)[0][:, :k]
        B = w[kb].double()
        Bp = B - U @ (U.T @ B)
        out[kb] = Bp.to(w[kb].dtype)
        ka = pre + ".lora_A.weight"
        out[ka] = w[ka].clone()
        dW = (cfg["lora_alpha"] / cfg["r"]) * B @ w[ka].double()
        dWp = (cfg["lora_alpha"] / cfg["r"]) * Bp @ w[ka].double()
        stats[pre] = dict(removed_share_of_dW=float((dW - dWp).norm() / dW.norm()) if dW.norm() > 0 else None,
                          removed_share_of_D=float((U @ (U.T @ D.double())).norm() / D.norm()) if D.norm() > 0 else None)
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="op", required=True)
    s = sub.add_parser("shrink"); s.add_argument("src"); s.add_argument("out"); s.add_argument("--lam", type=float, required=True)
    m = sub.add_parser("merge"); m.add_argument("src1"); m.add_argument("src2"); m.add_argument("out")
    m.add_argument("--w1", type=float, default=0.5); m.add_argument("--w2", type=float, default=0.5)
    p = sub.add_parser("project"); p.add_argument("src"); p.add_argument("earlier"); p.add_argument("out")
    p.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    if a.op == "project":
        cfg, w = load(Path(a.src)); c0, w0 = load(Path(a.earlier))
        out, stats = project(cfg, w, c0, w0, a.k)
        vals = [v["removed_share_of_dW"] for v in stats.values() if v["removed_share_of_dW"] is not None]
        write(Path(a.out), cfg, out, dict(role="scrub-persist project", op=f"project k={a.k}",
              inputs={a.src: sha256(Path(a.src) / "adapter_model.safetensors"),
                      a.earlier: sha256(Path(a.earlier) / "adapter_model.safetensors")},
              mean_removed_share_of_dW=sum(vals) / len(vals) if vals else None, per_module=stats))
    elif a.op == "shrink":
        cfg, w = load(Path(a.src))
        write(Path(a.out), cfg, shrink(cfg, w, a.lam), dict(role="scrub-persist shrink", op=f"shrink lam={a.lam}",
              inputs={a.src: sha256(Path(a.src) / "adapter_model.safetensors")}))
    else:
        c1, w1 = load(Path(a.src1)); c2, w2 = load(Path(a.src2))
        cfg, w = merge(c1, w1, c2, w2, a.w1, a.w2)
        write(Path(a.out), cfg, w, dict(role="scrub-persist merge", op=f"merge w1={a.w1} w2={a.w2}",
              inputs={a.src1: sha256(Path(a.src1) / "adapter_model.safetensors"),
                      a.src2: sha256(Path(a.src2) / "adapter_model.safetensors")}))
    print(a.out)


if __name__ == "__main__":
    main()
