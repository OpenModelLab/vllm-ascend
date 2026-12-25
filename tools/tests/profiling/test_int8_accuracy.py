# SPDX-License-Identifier: Apache-2.0
"""Synthetic checks for the three-way accuracy protocol. No device or question text required."""

import math
import os

import pytest

from tools.profiling.compare_int8_accuracy import compare_logits, pool
from tools.profiling.eval_int8_accuracy import VOCAB, N, engine_config, open_reference, reconstruction
from tools.profiling.run_int8_accuracy import logits_delta


def test_reconstruction():
    torch = pytest.importorskip("torch")
    ref = torch.tensor([[0, 1], [1, 3]], dtype=torch.bfloat16)
    q = torch.tensor([[0, 4], [1, 2]], dtype=torch.int8)
    scale = torch.tensor([0.25, 1], dtype=torch.bfloat16)
    row = reconstruction(ref, q, scale)
    assert row == dict(elements=4, norm=11, decoded=6, error=1, peak=1)
    assert pool([row])["cosine"] == pytest.approx(8 / math.sqrt(66))
    assert pool([row])["relative_l2"] == pytest.approx(1 / math.sqrt(11))
    with pytest.raises(ValueError, match="shape"):
        reconstruction(ref, q, scale[:, None])
    scale[0] = float("nan")
    with pytest.raises(ValueError, match="scale"):
        reconstruction(ref, q, scale)


def test_rank_pool():
    first = dict(elements=1, norm=1, decoded=0, error=1, peak=1)
    second = dict(elements=3, norm=99, decoded=99, error=0, peak=0)
    stats = pool([first, second])
    assert stats["relative_l2"] == pytest.approx(0.1)
    assert stats["rmse"] == 0.5
    with pytest.raises(ValueError, match="energy"):
        pool([dict(second, error=400)])


def test_logits():
    torch = pytest.importorskip("torch")
    x = torch.arange(12).view(2, 6)
    a = logits_delta(x, x)
    assert a["different"] == a["kl"] == 0 and a["top1"] == 2 and a["top5_shared"] == 10
    b = logits_delta(x, x + 5)
    assert b["rmse"] == 5 and b["kl"] == pytest.approx(0) and b["different"] == 12
    c = logits_delta(x, x.flip(1))
    assert c["top1"] == 0 and c["top5_shared"] == 8 and c["kl"] > 0
    with pytest.raises(ValueError, match="nonfinite"):
        logits_delta(x, x.float() * float("nan"))
    with pytest.raises(ValueError, match="matched"):
        logits_delta(x, x.T)


def test_same_settings():
    configs = [engine_config("tp2", mode) for mode in ("bf16", "offline", "online")]
    assert configs[1].pop("quantization") == "ascend"
    assert configs[2].pop("load_format") == "ascend_online"
    configs[2].pop("quantization_config")
    assert configs[0] == configs[1] == configs[2]


def example():
    items = {mode: dict(gpqa=dict(correct=90, choices="a" * 64)) for mode in ("bf16", "offline", "online")}
    meta = {mode: dict(logits="a" * 64, logprob_error=0) for mode in items}
    rows = [
        dict(
            left=a,
            right=b,
            rows=N,
            vocab=VOCAB,
            different=0,
            top1=N,
            top5_shared=5 * N,
            mae=0,
            rmse=0,
            maximum=0,
            cosine=1,
            kl=0,
            lost=0,
            gained=0,
            changed=0,
        )
        for a, b in (("bf16", "online"), ("bf16", "offline"), ("offline", "online"))
    ]
    return items, dict(meta=meta, comparisons=rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("vocab", 4),
        ("different", 1),
        ("top1", N + 1),
        ("top5_shared", 0),
        ("changed", 1),
        ("gained", 1),
        ("lost", 1),
        ("mae", 1),
        ("maximum", float("nan")),
        ("kl", -1),
        ("cosine", 12),
        ("left", "online"),
    ],
)
def test_corrupt(field, value):
    items, comparison = example()
    assert len(compare_logits(items, comparison)) == 3
    comparison["comparisons"][0][field] = value
    with pytest.raises(ValueError):
        compare_logits(items, comparison)


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux sealed anonymous file")
def test_reference(tmp_path):
    import fcntl

    from tools.profiling.bench_load_hif8 import seals

    src = tmp_path / "src"
    src.write_bytes(b"unchanged")
    with pytest.raises((OSError, ValueError)), open_reference(src, True):
        pytest.fail("accepted a regular file")
    assert src.read_bytes() == b"unchanged"
    fd = os.memfd_create("test", os.MFD_ALLOW_SEALING)
    try:
        path = f"/proc/{os.getpid()}/fd/{fd}"
        with open_reference(path, True) as writer:
            writer.write(b"weights")
        with pytest.raises(ValueError), open_reference(path, False):
            pytest.fail("accepted unsealed input")
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals())
        with open_reference(path, False) as reader:
            assert reader.read() == b"weights"
    finally:
        os.close(fd)


def engine_fixture(topology, mode):
    from tools.profiling.compare_parallel_load_memory import expected_shapes
    from tools.profiling.eval_int8_accuracy import DATASET, PROMPT_HASH

    ep = topology == "ep2"
    shapes = expected_shapes("moe", 2, ep)
    result = dict(
        topology=topology,
        mode=mode,
        cards=[0, 1],
        answers=["Paris", "42", "北京"],
        config=engine_config(topology, mode),
        audits=[],
        stable=[],
        weights=[],
        gpqa=dict(dataset=DATASET, prompt_hash=PROMPT_HASH, correct=90, choices="a" * 64, scores="a" * 64),
    )
    for rank in range(2):
        ids = list(range(rank * 128, rank * 128 + 128)) if ep else list(range(256))
        experts = {f"language_model.model.layers.{i}.mlp.experts.routed_experts": ids for i in range(40)}
        projections = {}
        units = {}
        for name, shape in shapes.items():
            units[name] = dict(source="c" * 64)
            if mode != "bf16":
                *extra, n, k = shape
                projections[name.replace(".experts.", ".experts.routed_experts.")] = dict(
                    weight_shape=[*extra, k, n], scale_shape=[*extra, n], weight="d" * 64, scale="a" * 64
                )
                units[name].update(elements=math.prod(shape), norm=1, decoded=1, error=0.01, peak=0.05)
        result["weights"].append(dict(rank=rank, units=units, experts=experts))
        if mode != "bf16":
            result["stable"].append(270)
            result["audits"].append(dict(rank=rank, projections=projections, experts=experts, captured=[1, 2, 3, 4]))
    return result


@pytest.mark.parametrize("topology", ["tp2", "ep2"])
def test_matching_engines(topology):
    from tools.profiling.compare_int8_accuracy import compare

    items, comparison = example()
    engines = {k: engine_fixture(topology, k) for k in items}
    rows, weights = compare(engines, comparison)
    assert len(weights) == 270 and rows[0]["weight_relative_l2"] == pytest.approx(0.1)
    assert rows[-1]["weight_relative_l2"] == 0
    audit = engines["online"]["audits"][0]
    key = next(iter(audit["projections"]))
    audit["projections"][key]["scale"] = "b" * 64
    with pytest.raises(ValueError, match="device weights"):
        compare(engines, comparison)
    audit["projections"][key]["scale"] = "a" * 64
    engines["bf16"]["weights"][0]["units"][key]["source"] = "f" * 64
    with pytest.raises(ValueError, match="BF16 reference"):
        compare(engines, comparison)


@pytest.mark.parametrize("field", ["rank", "experts", "units", "stable", "config", "prompt_hash"])
def test_mismatched_run(field):
    from tools.profiling.compare_int8_accuracy import validate_run

    item = engine_fixture("ep2", "online")
    if field in ("rank", "experts", "units"):
        item["weights"][0][field] = 1 if field == "rank" else {}
    elif field == "prompt_hash":
        item["gpqa"]["prompt_hash"] = "b" * 64
    else:
        item[field] = None
    with pytest.raises(ValueError):
        validate_run(item, "ep2", "online", [0, 1])
