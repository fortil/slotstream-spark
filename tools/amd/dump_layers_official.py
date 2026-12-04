"""Differential-debug companion for tools/amd/quality_step37.py: runs the OFFICIAL decoder
layers over one window (the validated H2 harness path: official Step3p7DecoderLayer modules,
weights from the bf16 checkpoint with the H2 on-the-fly MLX affine simulation) and saves the
hidden states after the embedding and after each layer, so the engine kernel path can be
compared layer by layer. Imports the harness helpers from the local copy of run_step37_h2.py
(next to this file), never modifying it.

Run inside the slotstream-amd container: PYTHONPATH=/work python
tools/amd/dump_layers_official.py --model-dir /models/step-3.7-flash-bf16 --code-dir
/models/step-3.7-flash-bf16 --wikitext-dir data/wikitext --out /cache/triton/qdump/official_hidden.pt
"""
import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the run_step37_h2 copy
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import run_step37_h2 as h2  # noqa: E402

N_LAYERS = 45


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--wikitext-dir", required=True)
    ap.add_argument("--window-len", type=int, default=2048)
    ap.add_argument("--sim-resident-bits", type=int, default=8)
    ap.add_argument("--sim-expert-bits", type=int, default=6)
    ap.add_argument("--sim-gs", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.wikitext_dir, "test_rows.json")) as f:
        rows = json.loads(f.read())
    tok = Tokenizer.from_file(os.path.join(args.code_dir, "tokenizer.json"))
    ids = [int(t) for t in tok.encode("\n\n".join(rows), add_special_tokens=False).ids]
    win_ids = torch.tensor(ids[:args.window_len], dtype=torch.long)

    raw_cfg = json.loads(open(os.path.join(args.model_dir, "config.json")).read())
    quant_cfg = raw_cfg.get("quantization") or raw_cfg.get("quantization_config")
    cfg_mod, mdl_mod = h2.load_step_modules(args.code_dir)
    cfg = cfg_mod.Step3p7TextConfig(**raw_cfg.get("text_config", raw_cfg))
    cfg._attn_implementation = "sdpa"

    reader = h2.ShardReader(args.model_dir)
    prefix = h2.detect_prefix(reader)
    with torch.no_grad():
        emb_w = h2.load_linear_or_tensor(reader, f"{prefix}model.embed_tokens", quant_cfg,
                                         sim_bits=args.sim_resident_bits, sim_gs=args.sim_gs)
        H = F.embedding(win_ids.cuda(), emb_w).unsqueeze(0)      # [1, W, hidden] bf16
        del emb_w
        torch.cuda.empty_cache()
        pos = torch.arange(args.window_len, device="cuda").unsqueeze(0)
        dummy_e = torch.empty((1, args.window_len, cfg.hidden_size), device="cuda",
                              dtype=torch.bfloat16)
        mask_kwargs = {"config": cfg, "attention_mask": None, "past_key_values": None,
                       "position_ids": pos, mdl_mod._MASK_INPUT_EMBEDS_ARG: dummy_e}
        masks = {"full_attention": mdl_mod.create_causal_mask(**mask_kwargs),
                 "sliding_attention": mdl_mod.create_sliding_window_causal_mask(**mask_kwargs)}
        del dummy_e

        outs = [H[0].detach().cpu().clone()]
        for L in range(N_LAYERS):
            with torch.device("meta"):
                layer = mdl_mod.Step3p7DecoderLayer(cfg, layer_idx=L)
            layer.self_attn.rotary_emb = mdl_mod.Step3p7RotaryEmbedding(cfg, device="cuda",
                                                                        layer_idx=L)
            h2.load_layer_weights(layer, reader, prefix, L, quant_cfg, True,
                                  sim_res_bits=args.sim_resident_bits,
                                  sim_exp_bits=args.sim_expert_bits, sim_gs=args.sim_gs)
            layer.eval()
            y = layer(H, attention_mask=masks[layer.attention_type], position_ids=pos,
                      cache_position=pos[0])
            H = y[0] if isinstance(y, tuple) else y
            outs.append(H[0].detach().cpu().clone())
            print(f"official layer {L} done", flush=True)
            del layer
            reader.close()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(torch.stack(outs), args.out)
    print(f"saved {args.out} {tuple(torch.stack(outs).shape)}", flush=True)


if __name__ == "__main__":
    main()
