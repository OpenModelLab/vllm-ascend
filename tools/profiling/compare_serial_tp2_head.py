# SPDX-License-Identifier: Apache-2.0
"""Match serial TP2 decode positions across graph and eager runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.profiling.compare_int8_startup import write
from tools.profiling.compare_joint_int8_fusion import bf16_digest, is_digest, row_metrics
from tools.profiling.compare_joint_lm_head import K, N
from tools.profiling.compare_tp2_joint_head import TRIALS, joint, load_reports

PAIRS = (
    ("int8-eager", "int8-graph"),
    ("int8-eager", "int8-split"),
    ("int8-graph", "int8-split"),
    ("mxfp8-eager", "mxfp8-graph"),
)


def positions(data):
    """Align observed projections with greedy token IDs, including an optional lookahead."""
    batches = data["batches"]
    ranks = data["ranks"]
    if data["serial"] is not True or len(batches) != 3 or any(len(b) != 1 for b in batches):
        raise ValueError("expected three single-request batches")
    if len(ranks) != 2:
        raise ValueError("expected both TP ranks")
    count = ranks[0]["generation_calls"]
    for rank in ranks:
        if rank["generation_calls"] != count or [len(p) for p in rank["parts"]] != [1] * count:
            raise ValueError("expected a single projection per call")
        if rank["graph"] and rank["replays"] != {"1": count - len(batches)}:
            raise ValueError("unexpected serial decode replay count")
    excess = count - sum(len(b[0]["tokens"]) for b in batches)
    if excess not in (0, len(batches)):
        raise ValueError("ambiguous serial projection boundaries")
    prompts = set()
    index = []
    for batch in batches:
        entry = batch[0]
        prompt, tokens = entry["prompt"], entry["tokens"]
        if not is_digest(prompt) or prompt in prompts or not 1 <= len(tokens) <= 24:
            raise ValueError("invalid prompt or token count")
        prompts.add(prompt)
        for step, token in enumerate(tokens):
            if type(token) is not int or token < 0 or token >= N:
                raise ValueError("bad output token")
            best = min((r["parts"][len(index)][0]["online"][0] for r in ranks), key=lambda p: (-p[1], p[0]))
            if best[0] != token:
                raise ValueError("projection does not predict the emitted greedy token")
            index.append((prompt, step, token))
        if excess:
            # In async runs one projection may already be in flight at EOS.
            # Never present that extra row as a token returned by generate().
            if tokens[-1] not in (151645, 151643) or any(t in (151645, 151643) for t in tokens[:-1]):
                raise ValueError("extra row without a terminal Qwen3 EOS")
            index.append((prompt, len(tokens), None))
    return index


def verify_arrays(rank, hidden, scores, k=K, width=N // 2):
    n = rank["generation_calls"]
    if (
        hidden.shape != (n, k)
        or scores.shape != (n, width)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid projection array")
    for i in range(n):
        if bf16_digest(hidden[i]) != rank["hidden"][i]:
            raise ValueError("wrong hidden state")
        if hashlib.sha256(scores[i].tobytes()).hexdigest() != rank["local"][i]:
            raise ValueError("wrong vocabulary slice")
        top = rank["parts"][i][0]["online"]
        start = rank["span"][0]
        # Each local candidate must also agree with the saved scores, including ties.
        ids = np.argsort(-scores[i], kind="stable")[:5]
        if top != [[int(t) + start, float(scores[i, t])] for t in ids]:
            raise ValueError("wrong local top five")


def arrays(root, tag, ranks):
    states = []
    shards = []
    for r in sorted(ranks, key=lambda r: r["rank"]):
        with np.load(root / f"{tag}.rank{r['rank']}.npz", allow_pickle=False) as f:
            h, y = f["hidden"], f["scores"]
        verify_arrays(r, h, y)
        states.append(h)
        shards.append(y)
    if not np.array_equal(*states):
        raise ValueError("TP ranks used different inputs")
    return dict(hidden=states[0], scores=np.concatenate(shards, axis=1))


def pair_rows(records, observations):
    changes = []
    returned = []
    details = []
    for left, right in PAIRS:
        a, b = records[left], records[right]
        index = positions(a)
        if index != positions(b) or a["text"] != b["text"] or a["cards"] != b["cards"]:
            raise ValueError("unmatched request, token or card order")
        for kind in ("hidden", "scores"):
            x, y = observations[left][kind], observations[right][kind]
            if x.shape != y.shape or len(x) != len(index):
                raise ValueError("row count mismatch")
            keys = dict(left=left, right=right, kind=kind)
            changes.append(dict(**keys, **row_metrics(x, y)))
            keep = [t is not None for _, _, t in index]
            returned.append(dict(**keys, **row_metrics(x[keep], y[keep])))
            for i, (prompt, step, token) in enumerate(index):
                details.append(
                    dict(
                        **keys,
                        call=i + 1,
                        prompt=prompt,
                        step=step,
                        token=token,
                        **row_metrics(x[i : i + 1], y[i : i + 1]),
                    )
                )
    return changes, details, returned


def compare(root):
    records = {}
    observations = {}
    results = []
    scores = []
    ranks = []
    for tag in TRIALS:
        data = json.loads((root / f"{tag}.json").read_bytes())
        summary, workers, rows = joint(data, load_reports(root / f"{tag}.log"), tag, serial=True)
        positions(data)
        records[tag] = data
        observations[tag] = arrays(root, tag, data["ranks"])
        results.append(summary)
        scores.extend(rows)
        ranks.extend(workers)
    if len({x["cards"] for x in results}) != 1:
        raise ValueError("expected the same TP pair in every run")
    changes, details, returned = pair_rows(records, observations)
    return dict(results=results, ranks=ranks, scores=scores, changes=changes, details=details, returned=returned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    directory = parser.parse_args().root
    for name, table in compare(directory).items():
        write(directory / f"{name}.csv", table)
