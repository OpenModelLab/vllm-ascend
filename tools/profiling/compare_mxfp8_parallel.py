# SPDX-License-Identifier: Apache-2.0
"""Compare matched TP2/EP2 prefill traces. Run on CPU, outside the timed path."""

import argparse
import json
from pathlib import Path


def difference(x, y):
    import torch

    if x.shape != y.shape or x.dtype != y.dtype or not x.numel():
        raise ValueError(f"incompatible tensors: {x.shape} {y.shape} {x.dtype} {y.dtype}")
    d = x.double() - y.double()
    if not torch.isfinite(d).all():
        raise ValueError("nonfinite trace")
    return dict(n=d.numel(), changed=d.count_nonzero().item(), maximum=d.abs().max().item(), mean=d.abs().mean().item())


def dequant(values, scales):
    import torch

    if values.dtype != torch.uint8 or scales.dtype != torch.uint8 or values.shape[-1] % 32:
        raise ValueError("expected MXFP8 bytes")
    raw = values.contiguous().view(torch.float8_e4m3fn).double()
    if scales.numel() * 32 != raw.numel() or (scales == 255).any() or not torch.isfinite(raw).all():
        raise ValueError("invalid MXFP8 block")
    exp = scales.reshape(*values.shape[:-1], -1).int() - 127
    return torch.ldexp(raw.reshape(*exp.shape, 32), exp.unsqueeze(-1)).reshape_as(raw)


def reference(q, scale, w, ws):
    x = dequant(q, scale)
    weights = dequant(w.T, ws.transpose(0, 1))
    first, second = x.chunk(2, dim=-1)
    lo, hi = weights.chunk(2, dim=-1)
    return first @ lo.T, second @ hi.T


def validate_result(data):
    import math

    before = data["before"]
    traced = data["traced"]
    if before != data["after"] or (data["mode"] == "native" and before != traced):
        raise ValueError("unstable generation")
    for output in (before, traced):
        scores = dict(output["scores"])
        if (
            not before["prompt_ids"]
            or output["prompt_ids"] != before["prompt_ids"]
            or len(scores) != 5
            or len(output["scores"]) != 5
            or not all(math.isfinite(x) for x in scores.values())
            or scores.get(output["token"]) != max(scores.values())
        ):
            raise ValueError("invalid prompt or greedy result")


def validate_effect(mode, result, tp):
    layers = result["layers"]
    if len(layers) != 40 or any(layers[0][key]["changed"] for key in ("norm", "residual", "gate", "weights", "ids")):
        raise ValueError("different inputs to the first MoE")
    if mode != "native" and any(result[f"partial{rank}"]["changed"] for rank in (0, 1)):
        raise ValueError("a split EP projection differs from TP")
    check = {"first": 1, "tp_order": 40, "native": 0, "split": 0}[mode]
    for layer in layers[:check]:
        if any(metric["changed"] for metric in layer.values() if isinstance(metric, dict)):
            raise ValueError("TP ordering did not restore the trace")
    if mode == "tp_order" and result["output"] != tp:
        raise ValueError("TP ordering did not restore the output")


def compare_qa(tp, ep):
    from tools.profiling.bench_qwen3_mxfp8 import questions

    rows = []
    for i, ((prompt, target), a, b) in enumerate(zip(questions(), tp, ep, strict=True)):
        for answer in (a, b):
            if answer["question"] != prompt or answer["target"] != target or not answer["ids"]:
                raise ValueError("mismatched QA probe")
        first = next(
            (j for j, (u, v) in enumerate(zip(a["ids"], b["ids"], strict=False)) if u != v),
            min(len(a["ids"]), len(b["ids"])),
        )
        rows.append(
            dict(
                index=i,
                closed=target is not None,
                tp_correct=None if target is None else target == a["text"],
                ep_correct=None if target is None else target == b["text"],
                same_text=a["text"] == b["text"],
                same_ids=a["ids"] == b["ids"],
                common_prefix=first,
                tp_len=len(a["ids"]),
                ep_len=len(b["ids"]),
            )
        )
    return rows


def load_pair(root):
    from safetensors.torch import load_file

    data = json.loads((root / "meta.json").read_text())
    if [r["rank"] for r in data["ranks"]] != [0, 1]:
        raise ValueError("missing rank")
    tensors = [load_file(root / f"rank{i}.safetensors") for i in range(2)]
    validate_trace(data, tensors)
    return data, tensors


def validate_trace(data, tensors):
    import torch

    validate_result(data)
    ep = data["ep"]
    if not torch.equal(tensors[0]["0.x"], tensors[1]["0.x"]):
        raise ValueError("different input replicas")
    for rank, (worker, rank_t) in enumerate(zip(data["ranks"], tensors, strict=True)):
        if len(worker["layers"]) != 40 or worker["rank"] != rank:
            raise ValueError("wrong coverage")
        for i in range(40):
            desc = worker["layers"][str(i)]
            if desc["comm"] != "AllGatherCommImpl" or desc["ep"] != ep:
                raise ValueError("unexpected dispatch")
            for key in ("norm", "residual", "gate", "ids", "weights", "mlp", "block"):
                name = f"{i}.{key}"
                if not torch.equal(rank_t[name], tensors[0][name]):
                    raise ValueError(f"different replica at {name}")
        layout = worker["layers"]["0"]
        start = rank * 128 if ep else 0
        if layout["experts"] != list(range(start, start + (128 if ep else 256))) or layout["group_type"] != 1:
            raise ValueError("unexpected expert order")
        ids = rank_t["0.ids"].long().flatten()
        if not torch.equal(
            torch.bincount(ids, minlength=256)[start : start + len(layout["experts"])], rank_t["0.groups"]
        ):
            raise ValueError("expert histogram differs")
        if not torch.equal(rank_t["0.groups"].cumsum(0), rank_t["0.ends"]):
            raise ValueError("incorrect cumulative group bounds")
        for k in ("0.s1", "0.s2"):
            rank_t[k] = rank_t[k].view(torch.uint8)


def first_layer(t, e):
    import torch

    counts = [int(r["0.groups"].sum()) for r in e]
    if sum(counts) != t[0]["0.ids"].numel():
        raise ValueError("incomplete active rows")

    def ep_rows(k):
        return torch.cat([r["0." + k][:n] for r, n in zip(e, counts, strict=True)])

    def pair(k):
        return torch.cat([r["0." + k] for r in t], 1)

    same = {}
    for k in ("x", "q1", "s1"):
        val = t[0]["0." + k]
        if not torch.equal(t[1]["0." + k], val):
            raise ValueError(f"unexpected TP {k}")
        same[k] = difference(val, e[0]["0.x"] if k == "x" else ep_rows(k))
    for k in ("q2", "s2", "w2_weight", "w2_weight_scale"):
        same[k] = difference(pair(k), ep_rows(k) if k in ("q2", "s2") else torch.cat([r["0." + k] for r in e]))
    if any(v["changed"] for v in same.values()):
        raise ValueError(f"GMM inputs differ {same}")
    lo, hi = [r["0.down"] for r in t]
    joined = lo + hi
    full = ep_rows("down")
    A, S, W, T = [pair(k) for k in ("q2", "s2", "w2_weight", "w2_weight_scale")]
    left = []
    right = []
    groups = t[0]["0.groups"]
    pos = 0
    for i, n in enumerate(groups[groups > 0].tolist()):
        x, y = reference(A[pos : pos + n], S[pos : pos + n], W[i], T[i])
        left.append(x)
        right.append(y)
        pos += n
    left_sum = torch.cat(left)
    right_sum = torch.cat(right)
    split = left_sum.bfloat16() + right_sum.bfloat16()
    whole = (left_sum + right_sum).bfloat16()
    return dict(
        matched_inputs=same,
        active_experts=len(left),
        rows=counts,
        down=difference(joined, full),
        left_ref=difference(left_sum.bfloat16(), lo),
        right_ref=difference(right_sum.bfloat16(), hi),
        split_ref=difference(split, joined),
        whole_ref=difference(whole, full),
        predicted=difference(split, whole),
        explained=int(((split == joined) & (whole == full) & (joined != full)).sum()),
    )


def compare_layers(t, x):
    import torch

    rows = []
    for i in range(40):
        names = ("norm", "residual", "gate", "ids", "weights", "mlp", "block")
        stats = {k: difference(t[0][f"{i}.{k}"], x[0][f"{i}.{k}"]) for k in names}
        for rank in (0, 1):
            stats[f"routed{rank}"] = difference(t[rank][f"{i}.routed"], x[rank][f"{i}.routed"])
        a, b = [z[0][f"{i}.ids"].sort(dim=1).values for z in (t, x)]
        stats["tokens_with_different_experts"] = int(torch.any(a != b, dim=1).sum())
        stats["tokens_with_different_order"] = int(torch.any(t[0][f"{i}.ids"] != x[0][f"{i}.ids"], dim=1).sum())
        rows.append(stats)
    return rows


def analyze(tp_root, ep_root):
    tm, t = load_pair(tp_root)
    em, e = load_pair(ep_root)
    if tm["mode"] != "native" or tm["ep"] or not em["ep"] or tm["before"]["prompt_ids"] != em["before"]["prompt_ids"]:
        raise ValueError("expected same prompt with TP2 then EP2")
    rows = first_layer(t, e)
    modes = {}
    for mode in ("native", "split", "first", "tp_order"):
        meta, x = (em, e) if mode == "native" else load_pair(ep_root / mode)
        if meta.get("mode", "native") != mode or meta["before"] != em["before"] or not meta["ep"]:
            raise ValueError("wrong intervention or prompt")
        stats = compare_layers(t, x)
        result = dict(output=meta["traced"], layers=stats)
        if mode != "native":
            counts = [int(r["0.groups"].sum()) for r in x]
            for rank in range(2):
                import torch

                joined = torch.cat([r[f"0.part{rank}"][:n] for r, n in zip(x, counts, strict=True)])
                result[f"partial{rank}"] = difference(t[rank]["0.down"], joined)
        print(
            "COMPARE",
            mode,
            meta["traced"]["token"],
            meta["traced"]["scores"],
            [z["block"]["changed"] for z in stats[:5]],
            sum(z["block"]["changed"] != 0 for z in stats),
            flush=True,
        )
        validate_effect(mode, result, tm["before"])
        modes[mode] = result
    qa = []
    if any((root / "qa.json").exists() for root in (tp_root, ep_root)):
        qa = compare_qa(*(json.loads((root / "qa.json").read_text()) for root in (tp_root, ep_root)))
    return dict(qa=qa, tp=tm["before"], ep=em["before"], first=rows, modes=modes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tp", type=Path)
    p.add_argument("ep", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(analyze(args.tp, args.ep), allow_nan=False))
    print("PASS", args.output)
