"""Quality pass of the packed Mix B artifact through the real engine kernels (plan v2 steps
9-10).

Structure mirrors the validated H2 layer-by-layer harness (familias-step-h2.md): the hidden
states of all windows live on the GPU and the loop runs ONCE over the 45 layers, so each 6-bit
pool layer streams from experts.bin exactly once (42 x 3.7 GB). Every layer chunk goes through
the serving path - rms_norm, the 8-bit affine GEMMs, per-head q/k norms, rope from the
layer-type tables, the KV cache write (contiguous on full layers, the 512 ring on sliding
layers), attn_prefill with the causal or sliding-window causal mask, o_proj, the residual adds,
the router, the fused 6-bit MoE prefill with the rank-order weighted sum and the shared expert,
each with its layer's SwiGLU clamp. Scoring is the packed lm_head over every position
(teacher-forced NLL, tokens 1..W-1), the same protocol as the H2 sweeps, so the result compares
against the frozen H2 figures under the contract perplexity gate (|PPL_engine / PPL_bf16 - 1|
<= oracle_rel_tol).
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from slotstream_spark.kernels import affine_ref
from slotstream_spark.kernels.attn_step37 import attn_prefill
from slotstream_spark.kernels.fused_moe6_affine import fused_moe6, shared_expert
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order
from slotstream_spark.kernels.gemm_affine import gemm
from slotstream_spark.model.families import STEP37
from slotstream_spark.model.families import backend_ops as ops
from slotstream_spark.model.families.loader import MixBLoader

H, D, HKV, TOPK = (STEP37.hidden_size, STEP37.head_dim, STEP37.kv_groups, STEP37.top_k)
VOCAB = STEP37.vocab_size


def _dequant_resident(loader, key):
    w = loader.resident_affine(key, device="cuda")
    return affine_ref.dequant(w.q, w.s, w.b, w.bits, w.gs).to(torch.bfloat16)


def _preload_residents(loader):
    """All 45 layers of resident weights on the GPU, quantized (the kernels dequantize in the
    tile); the embedding table comes back dequantized for the lookup. ~7 GiB total on UMA."""
    res = {}
    for l in range(STEP37.num_layers):
        r = {
            "in_norm": loader.norm_weight(f"model.layers.{l}.input_layernorm").cuda(),
            "post_norm": loader.norm_weight(f"model.layers.{l}.post_attention_layernorm").cuda(),
            "q_norm": loader.norm_weight(f"model.layers.{l}.self_attn.q_norm").cuda(),
            "k_norm": loader.norm_weight(f"model.layers.{l}.self_attn.k_norm").cuda(),
        }
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj"):
            r[proj] = loader.resident_affine(f"model.layers.{l}.self_attn.{proj}", device="cuda")
        if l in STEP37.moe_layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                r[f"share_{proj}"] = loader.resident_affine(
                    f"model.layers.{l}.share_expert.{proj}", device="cuda")
            r["router"] = loader.resident_affine(f"model.layers.{l}.moe.gate", device="cuda")
            r["router_bias"] = loader.router_bias(l).cuda()
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                r[f"mlp_{proj}"] = loader.resident_affine(
                    f"model.layers.{l}.mlp.{proj}", device="cuda")
        res[l] = r
        if l % 8 == 0:
            print(f"  residents {l}/45", flush=True)
    embed = _dequant_resident(loader, "model.embed_tokens")
    return res, embed


def _rope_tables(kind, positions):
    """Both layer types carry the llama3 frequency scaling (verified against the official
    Step3p7RotaryEmbedding: the sliding inv_freq equals the llama3-smoothed theta-10000
    table, ratio 0.736 in the mid band - the plain theta table is wrong there)."""
    llama3 = tuple(v for k, v in STEP37.rope_scaling if k != "rope_type")
    if kind == "full":
        return ops.rope_tables(64, STEP37.rope_theta_full, positions, device="cuda",
                               llama3=llama3)
    return ops.rope_tables(D, STEP37.rope_theta_sliding, positions, device="cuda",
                           llama3=llama3)


def _layer_chunk(x, r, kcache, vcache, pos0, kind, cos, sin, pool, limits, traces_out=None):
    """One prompt chunk through one decoder layer. x bf16 [T, H] in, bf16 [T, H] out.
    traces_out, when given, receives the router ids [T, top_k] int16 for the CLOCK workloads."""
    t_len = x.shape[0]
    hq = r["q_proj"].n // D
    ct, st = cos[pos0:pos0 + t_len][:, None, :], sin[pos0:pos0 + t_len][:, None, :]
    normed = ops.rms_norm(x, r["in_norm"])
    q = gemm(normed, r["q_proj"]).to(torch.bfloat16).reshape(t_len, hq, D)
    k = gemm(normed, r["k_proj"]).to(torch.bfloat16).reshape(t_len, HKV, D)
    v = gemm(normed, r["v_proj"]).to(torch.bfloat16).reshape(t_len, HKV, D)
    gate = gemm(normed, r["g_proj"])
    q = ops.rms_norm(q, r["q_norm"])
    k = ops.rms_norm(k, r["k_norm"])
    q, k = ops.rope_apply(q, k, ct, st)
    # LINEAR cache for the chunk (ring addressing cannot serve a prefill chunk: its own
    # writes would collide with the old keys its early queries still need); the window
    # mask rides on window=512, the cache rows stay 0..pos0+T-1
    kcache[pos0:pos0 + t_len] = k
    vcache[pos0:pos0 + t_len] = v
    att = torch.empty(t_len, hq, D, dtype=torch.float32, device="cuda")
    attn_prefill(q.contiguous(), kcache, vcache, gate, att, pos0,
                 window=STEP37.sliding_window if kind == "sliding" else 0,
                 cache_ring=False)
    o = gemm(att.to(torch.bfloat16).reshape(t_len, hq * D), r["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, r["post_norm"])
    limit_e, limit_s = limits
    if pool is None:
        h = ops.silu_clamp(gemm(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                           gemm(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
        return (x.float() + gemm(h, r["mlp_down_proj"])).to(torch.bfloat16)
    ids, wt = ops.router_top8_batch(normed2, r["router"], r["router_bias"])
    if traces_out is not None:
        traces_out[:] = ids.to(torch.int16).cpu().numpy()
    slots = ids.reshape(-1).contiguous()
    row_token = torch.arange(t_len, dtype=torch.int32, device="cuda").repeat_interleave(TOPK)
    h_buf = torch.empty(t_len * TOPK, STEP37.moe_intermediate, dtype=torch.bfloat16,
                        device="cuda")
    out_rows = torch.empty(t_len * TOPK, H, dtype=torch.float32, device="cuda")
    fused_moe6(normed2, row_token, wt.reshape(-1).contiguous(), slots, pool, h_buf,
               out_rows, STEP37, limit=limit_e)
    acc = combine_rank_order(out_rows, t_len, TOPK)
    acc = acc + shared_expert(normed2, r["share_gate_proj"], r["share_up_proj"],
                              r["share_down_proj"], limit=limit_s)
    return (x.float() + acc).to(torch.bfloat16)


def run(args):
    loader = MixBLoader(args.artifact, num_experts=STEP37.num_experts)
    t0 = time.time()
    res, embed = _preload_residents(loader)
    lm_head = loader.resident_affine("lm_head", device="cuda")
    final_w = loader.norm_weight("model.norm").cuda()   # the key already carries .weight
    print(f"residents loaded in {time.time() - t0:.0f}s", flush=True)

    if args.rows_file is not None:
        rows = json.loads(args.rows_file.read_text())
        rows_sha = "unpinned"
    else:
        rows_file = args.wikitext_dir / "test_rows.json"
        pin_file = args.wikitext_dir / "test_rows.sha256"
        rows = json.loads(rows_file.read_text())
        rows_sha = hashlib.sha256(rows_file.read_bytes()).hexdigest()
        if rows_sha != pin_file.read_text().strip():
            raise SystemExit("wikitext sha mismatch against the pin")
    # the H2 tokenization, character for character: join with blank lines, encode without
    # special tokens - same ids_sha256 basis as the frozen H2 PPL figures
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = [int(t) for t in tok.encode("\n\n".join(rows), add_special_tokens=False).ids]
    n_win = min(args.windows, len(ids) // args.window_len)
    ids = torch.tensor([ids[i * args.window_len:(i + 1) * args.window_len]
                        for i in range(n_win)], dtype=torch.long)
    print(f"tokenized wikitext: {ids.numel()} tokens -> {n_win} windows x {args.window_len} "
          f"(rows_sha={rows_sha[:12]})", flush=True)

    w_len = args.window_len
    h = embed[ids.reshape(-1).cuda()].reshape(n_win, w_len, H)
    kcache = torch.empty(w_len, HKV, D, dtype=torch.bfloat16, device="cuda")
    vcache = torch.empty(w_len, HKV, D, dtype=torch.bfloat16, device="cuda")
    del embed
    torch.cuda.empty_cache()

    traces = np.zeros((n_win * w_len, STEP37.moe_layers[-1] - 2, STEP37.top_k),
                      dtype=np.int16) if args.save_traces else None
    t1 = time.time()
    dumps = [h[0].detach().clone().cpu()] if args.dump_hidden else None
    for l in range(STEP37.num_layers):
        kind = "full" if l in STEP37.full_layers else "sliding"
        cos, sin = _rope_tables(kind, w_len)
        limits = (STEP37.swiglu_limit_experts.get(l, 0.0),
                  STEP37.swiglu_limit_shared.get(l, 0.0))
        pool = None
        if l in STEP37.moe_layers:
            pool = loader.pool_layer(loader.pool_layer_of(l), device="cuda")
        moe_idx = (l - 3) if l in STEP37.moe_layers else None
        for w in range(n_win):
            xw = h[w]
            for c0 in range(0, w_len, args.chunk):
                row = w * w_len + c0
                t_out = None if traces is None or moe_idx is None else traces[row:row + args.chunk, moe_idx]
                xw[c0:c0 + args.chunk] = _layer_chunk(
                    xw[c0:c0 + args.chunk], res[l], kcache, vcache, c0, kind, cos, sin,
                    pool, limits, traces_out=t_out)
        if dumps is not None:
            dumps.append(h[0].detach().clone().cpu())
        if pool is not None:
            del pool
            torch.cuda.empty_cache()
        if l % 4 == 0:
            print(f"  layer {l}/45 done ({time.time() - t1:.0f}s)", flush=True)
    print(f"layers done in {time.time() - t1:.0f}s", flush=True)
    if traces is not None:
        args.save_traces.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_traces, traces)
        print(f"routing traces saved: {args.save_traces} {traces.shape}", flush=True)
    if dumps is not None:
        args.dump_hidden.parent.mkdir(parents=True, exist_ok=True)
        torch.save(torch.stack(dumps), args.dump_hidden)
        print(f"hidden dump saved: {args.dump_hidden} "
              f"{tuple(torch.stack(dumps).shape)}", flush=True)

    t2 = time.time()
    total_nll, total_toks, per_win = 0.0, 0, []
    for w in range(n_win):
        hn = ops.rms_norm(h[w], final_w)
        logits = gemm(hn, lm_head)
        tgt = ids[w, 1:].cuda()
        win_nll = float(F.cross_entropy(logits[:-1], tgt, reduction="sum").item())
        nt = w_len - 1
        total_nll += win_nll
        total_toks += nt
        per_win.append({"window": w, "nll": win_nll, "tokens": nt,
                        "ppl": math.exp(win_nll / nt)})
        del logits
        torch.cuda.empty_cache()
    ppl = math.exp(total_nll / total_toks)
    summary = {
        "label": args.label, "artifact": args.artifact.name, "windows": n_win,
        "rows_sha": rows_sha,
        "window_len": w_len, "chunk": args.chunk, "tokens": total_toks,
        "nll_sum": total_nll, "ppl": ppl,
        "ppl_h2_bf16_reference": 1.8388, "ppl_h2_mixb_layerharness": 1.8480,
        "seconds_layers": time.time() - t1, "seconds_lm_head": time.time() - t2,
        "per_window": per_win,
    }
    print(json.dumps(summary, indent=2), flush=True)
    print(f"FINAL PPL = {ppl:.4f} over {n_win} windows ({total_toks} tokens) "
          f"(H2 bf16 reference 1.8388, H2 Mix B layer harness 1.8480)", flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--wikitext-dir", type=Path, default=None)
    ap.add_argument("--rows-file", type=Path, default=None,
                    help="JSON list of text lines as the corpus (regime captures); with it, "
                         "--wikitext-dir is not required and the sha pin does not apply")
    ap.add_argument("--tokenizer", required=True, type=Path,
                    help="tokenizer.json of the source checkpoint")
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--window-len", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--label", default="mixb-engine-kernels")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional JSON copy; the summary always prints to stdout (the "
                         "container work tree is read-only)")
    ap.add_argument("--dump-hidden", type=Path, default=None,
                    help="save the window-0 hidden states after the embedding and after each "
                         "layer (differential debugging vs the official path)")
    ap.add_argument("--save-traces", type=Path, default=None,
                    help="save the routing traces [n_win*W, 42, top_k] int16 for the CLOCK "
                         "workload simulation (plan step 10)")
    args = ap.parse_args()
    if args.chunk > STEP37.sliding_window:
        raise SystemExit("chunk must not exceed the 512 sliding window: the harness writes "
                         "a chunk's KV before attending it, and a longer chunk would leave "
                         "ring rows holding FUTURE positions' keys when they are read")
    run(args)


if __name__ == "__main__":
    main()
