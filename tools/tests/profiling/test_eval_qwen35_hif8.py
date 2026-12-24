# SPDX-License-Identifier: Apache-2.0
import pytest

from tools.profiling.compare_qwen35_hif8 import compare, parity, public_record
from tools.profiling.eval_qwen3_mxfp8 import SIZES
from tools.profiling.eval_qwen35_hif8 import CASES, DATASET
from tools.profiling.eval_qwen35_mxfp8 import METHODS, expected_shapes


def sample(source):
    rows = {}
    bf = source == "bf16"
    for k, s in expected_shapes().items():
        expert = len(s) == 3
        method = METHODS[source][expert]
        if source == "online":
            method = "AscendOnlineHiF8MoEMethod" if expert else "AscendOnlineHiF8LinearMethod"
        rows[k] = dict(
            method=method,
            weight="a" * 64,
            scale=None if bf else "b" * 64,
            shape=s[::-1] if bf and not expert else s,
            scale_shape=s[:-2] + s[-1:],
            dtype="torch.bfloat16" if bf else "torch.uint8",
            scale_dtype="torch.float32",
        )
    return dict(
        source=source,
        model="Qwen3.5-35B-A3B" + ("" if bf else "-FP8"),
        offline=source == "offline",
        card="7",
        affinity=[1, 2],
        stable=0 if bf else 270,
        audit=dict(device="A5", graph_mode="FULL_DECODE_ONLY", captured=list(SIZES), total=35894659456, rows=rows),
        gpqa=dict(
            dataset=DATASET,
            prompt_hash="b" * 64,
            labels=[1, 2, 3, 4],
            scores=[[1, 0, 0, 0] for _ in range(198)],
            gold=[0] * 198,
        ),
        prefills=[[13]] * 198,
        bench=[
            dict(
                batch=b,
                length=n,
                calls={str(b): 63},
                steps=[[n] * b] + [[1] * b] * 63,
                inputs="d" * 64,
                seconds=1.2,
                tokens=[[1] * 64 for _ in range(b)],
            )
            for b, n in CASES
            for _ in range(2)
        ],
    )


def test_parity_and_public_export():
    ref, on = sample("offline"), sample("online")
    result = compare(ref, on)
    assert parity(result) and result["correct"] == [198, 198]
    assert sum(x["total"] for x in result["contexts"]) == 8064
    published = public_record(ref)["gpqa"]
    assert set(published) == {
        "dataset",
        "prompt_hash",
        "correct",
        "total",
        "scores_sha256",
        "tied",
        "tied_correct",
        "shared_credit",
    }
    assert published["correct"] == 198
    on["gpqa"]["scores"][1][0] = 0.5
    assert not parity(compare(ref, on))
    bf = sample("bf16")
    on["gpqa"]["scores"][1][1] = 2
    r = compare(bf, on)
    assert r["matched"] == 197 and r["lost"] == 1 and r["gained"] == 0 and not parity(r)


def test_tie_break_and_shared_credit():
    bf, on = sample("bf16"), sample("online")
    on["gpqa"]["scores"][0] = [1, 1, 0, 0]
    on["gpqa"]["scores"][1] = [0, 1, 1, 0]
    row = public_record(on)["gpqa"]
    assert row["tied"] == 2 and row["tied_correct"] == 1
    assert row["correct"] == 197 and row["shared_credit"] == 196.5
    assert compare(bf, on)["changed_with_tie"] == 1


def test_repeats_must_be_stable():
    ref, on = sample("offline"), sample("online")
    for r in ref, on:
        r["bench"][-1]["tokens"][0][7] = 42
    result = compare(ref, on)
    assert result["contexts"][-1]["matched"] == 64 and not parity(result)


def test_bf16_source_is_not_a_block_fp8_reference():
    ref, on = sample("offline"), sample("online")
    ref["model"] = "Qwen3.5-35B-A3B"
    with pytest.raises(ValueError, match="source checkpoints"):
        compare(ref, on)
    on["model"] = ref["model"]
    assert parity(compare(ref, on))


def test_source_pair_is_not_a_parity_gate():
    a, b = sample("online"), sample("online")
    a["model"] = "Qwen3.5-35B-A3B"
    key = next(iter(b["audit"]["rows"]))
    b["audit"]["rows"][key]["weight"] = "c" * 64
    b["gpqa"]["scores"][0] = [0, 0, 0, 1]
    r = compare(a, b, source_pair=True)
    assert not parity(r) and r["matched"] == 197
    assert r["changed_weights"] == 1 and r["changed_scales"] == 0
    assert len(r["unchanged_pairs"]) == 269 and key not in r["unchanged_pairs"]
    with pytest.raises(ValueError, match="compare offline"):
        compare(a, b)
    with pytest.raises(ValueError, match="expected online"):
        compare(b, a, source_pair=True)
    with pytest.raises(ValueError, match="expected online"):
        compare(sample("offline"), b, source_pair=True)


def test_expand_bf16_experts(monkeypatch):
    import torch

    from tools.profiling import export_qwen35_hif8 as export

    key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    # Expanded view avoids allocating the full 1 GiB source.
    w = torch.arange(512).reshape(256, 2, 1).expand(256, 2, 512).reshape(256, 1024, 1).expand(256, 1024, 2048)
    monkeypatch.setattr(export, "convert", lambda x, s: (x[:, :1, :1],) * 3)
    out = export.transform_bf16([key], lambda _: w)
    assert len(out) == 256 * 2 * 3
    prefix = key.rsplit(".", 1)[0]
    assert out[prefix + ".8.gate_proj.weight"].item() == 16
    assert out[prefix + ".255.up_proj.weight_scale"].item() == 511
    with pytest.raises(ValueError, match="shape"):
        export.transform_bf16([key], lambda _: w[:1])


@pytest.mark.parametrize(
    "key",
    [
        "scale",
        "steps",
        "calls",
        "inputs",
        "dataset",
        "labels",
        "captured",
        "prefills",
        "stable",
        "model",
        "tokens",
        "affinity",
        "gold",
        "scores",
    ],
)
def test_reject_bad_run(key):
    ref, on = sample("offline"), sample("online")
    if key == "scale":
        next(iter(on["audit"]["rows"].values()))[key] = "e" * 64
    elif key in ("steps", "calls", "inputs", "tokens"):
        on["bench"][0][key] = {"steps": [], "calls": {}, "inputs": "a" * 64, "tokens": []}[key]
    elif key in ("dataset", "labels", "gold", "scores"):
        on["gpqa"][key] = {"dataset": "wrong", "labels": [1, 2, 3, 5], "gold": [1] * 198, "scores": []}[key]
    elif key == "captured":
        on["audit"][key] = []
    else:
        on[key] = []
    with pytest.raises(ValueError):
        compare(ref, on)
