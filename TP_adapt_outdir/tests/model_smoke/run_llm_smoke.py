"""Minimal DS41 5-layer model forward smoke on Ascend (TP1 or TP8).

Uses a local truncated config + dummy weights; no checkpoint/tokenizer needed.
Runs a few token-ids through vLLM and prints finish. This is an integration
smoke (does the patched DS41 path build/run at this TP size), NOT the spec
§10.5 numerical e2e.

Usage:
  python3 model_smoke/run_llm_smoke.py --tp 1 --tag tp1
  torchrun --nproc_per_node=8 .../run_llm_smoke.py --tp 8 --tag tp8
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


class HeadProbe:
    """Worker extension: report the actual local Q-head count each rank used.

    ``AscendDSAV41MetadataBuilder._a5_num_heads`` is pinned on the first
    metadata build from ``n_local_heads`` and is then passed as
    ``num_heads_q`` to the deployed metadata/op path (dsa_v41.py L1591/L1693).
    """

    def head_info(self):
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else -1
        model = getattr(self.model_runner, "model", None)
        pinned = set()
        local_heads = set()
        classes = set()
        if model is not None:
            for m in model.modules():
                v = getattr(m, "_a5_num_heads", None)
                if v is not None:
                    pinned.add(int(v))
                    classes.add(type(m).__name__)
                h = getattr(m, "n_local_heads", None)
                if isinstance(h, int):
                    local_heads.add(h)
        # Metadata builders live in attention groups, not under model.modules().
        import gc

        from vllm_ascend.attention.dsa_v41 import (
            AscendDSAV41StateMetadataBuilder as _Builder,
        )

        builder_heads = set()
        for obj in gc.get_objects():
            if isinstance(obj, _Builder) and obj._a5_num_heads is not None:
                builder_heads.add(int(obj._a5_num_heads))
        cfg = getattr(self.model_runner, "vllm_config", None)
        tp = (
            cfg.parallel_config.tensor_parallel_size
            if cfg is not None else None
        )
        return {
            "rank": rank,
            "tp": tp,
            "pinned_a5_num_heads": sorted(pinned),
            "builder_a5_num_heads": sorted(builder_heads),
            "n_local_heads_attr": sorted(local_heads),
            "pinned_classes": sorted(classes),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--model-dir", default="minimal_model_bf16",
                    help="directory under model_smoke/ (default: bf16, no quant)")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-num-seqs", type=int, default=2)
    ap.add_argument("--gpu-mem", type=float, default=0.55)
    ap.add_argument("--enforce-eager", action="store_true", default=True)
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    model_dir = args.model_dir
    if not os.path.isabs(model_dir):
        model_dir = os.path.join(base, model_dir)
    print(f"[smoke] model_dir={model_dir} tp={args.tp} tag={args.tag}", flush=True)

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=model_dir,
        tensor_parallel_size=args.tp,
        load_format="dummy",
        dtype="bfloat16",
        skip_tokenizer_init=True,
        language_model_only=True,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=512,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=False,
        worker_extension_cls="model_smoke.run_llm_smoke.HeadProbe",
        # Do not force "ascend": the 1017-style config declares native fp8
        # (block-wise FP8 + fp4 experts), which vLLM auto-detects.
        trust_remote_code=True,
    )
    print(f"[smoke] LLM constructed in {time.time()-t0:.1f}s", flush=True)

    prompts = [[0, 101, 102, 103, 104], [0, 201, 202, 203]]
    sp = SamplingParams(temperature=0.0, max_tokens=2)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    print(f"[smoke] generate done in {time.time()-t0:.1f}s", flush=True)
    for i, o in enumerate(outs):
        ids = list(o.outputs[0].token_ids)
        print(f"[smoke] prompt {i}: generated {ids}", flush=True)

    try:
        info = llm.collective_rpc("head_info")
        print(f"[smoke] head_info={json.dumps(info, sort_keys=True)}", flush=True)
    except Exception as e:  # probe is diagnostic only; do not fail the smoke
        info = {"error": f"{type(e).__name__}: {e}"}
        print(f"[smoke] head_info unavailable: {info['error']}", flush=True)

    summary = {
        "tag": args.tag,
        "tp": args.tp,
        "ok": True,
        "generated": [list(o.outputs[0].token_ids) for o in outs],
        "head_info": info,
    }
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), f"smoke_result_{args.tag}.json"
    )
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[smoke] PASS, wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
