# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.profiling.verify_online_lm_head import validate_gather


def make_ranks():
    ranks = []
    for i in range(2):
        ranks.append(
            dict(
                rank=i,
                name="lm_head",
                graph=True,
                replays={"1": 2},
                scheme="mxfp8",
                vocab=7,
                partition=4,
                span=[[0, 4], [4, 7]][i],
                generation_calls=2,
                generation_rows=3,
                generation_logits=(4 - i) * 3,
                offline_max_error=0,
                hidden=["x", "y"],
                local=[["a", "c"], ["b", "d"]][i],
                gathered=[["a", "b"], ["c", "d"]],
            )
        )
    return ranks


def test_gather_and_all_gather():
    ranks = make_ranks()
    assert validate_gather(ranks[::-1]) == 21
    ranks[1]["gathered"] = [None, None]
    assert validate_gather(ranks) == 21
    ranks[0]["gathered"] = [None, None]
    with pytest.raises(ValueError, match="incorrect TP gather"):
        validate_gather(ranks)


@pytest.mark.parametrize(
    "key,value",
    [
        ("rank", 0),
        ("span", [3, 7]),
        ("partition", 3),
        ("generation_logits", 12),
        ("hidden", ["x", "z"]),
        ("graph", False),
        ("replays", {}),
        ("offline_max_error", 0.01),
        ("local", ["b", "c"]),
        ("gathered", [["b", "a"], ["c", "d"]]),
        ("scheme", "int8"),
        ("generation_calls", 3),
    ],
)
def test_bad_shard(key, value):
    ranks = make_ranks()
    ranks[1][key] = value
    with pytest.raises(ValueError):
        validate_gather(ranks)


def test_hidden_digest_tracks_layout_and_row_order():
    import torch

    from tools.profiling.verify_online_lm_head import fingerprint

    x = torch.arange(30).reshape(3, 10).bfloat16()[:, 2:6]
    assert fingerprint(x) == fingerprint(x.contiguous())
    assert fingerprint(x) != fingerprint(x.flip(0))


@pytest.mark.parametrize("scheme", ["int8", "mxfp8"])
def test_backbone_recipe_is_explicit(scheme):
    from tools.profiling.verify_online_lm_head import head_recipe

    single = head_recipe(scheme, False)
    assert set(single) == {"lm_head"}
    assert head_recipe(scheme, True) == dict(single, linear=single["lm_head"])


def make_joint(scheme, graph):
    from tools.profiling.compare_joint_lm_head import K, N, expected
    from tools.profiling.verify_online_lm_head import head_recipe
    from tools.profiling.verify_qwen3_int8 import PACKED

    storage, load = expected(scheme)
    method = "AscendOnlineInt8LinearMethod" if scheme == "int8" else "AscendOnlineLinearMethod"
    trial = dict(
        rank=0,
        cards=["6"],
        model="Qwen3-8B",
        graph=graph,
        scheme=scheme,
        serial=False,
        name="lm_head",
        vocab=N,
        shape=[N, K],
        span=[0, N],
        partition=N,
        storage=storage,
        bf16_bytes=N * K * 2,
        scale_shape=[N] if scheme == "int8" else [64, N, 2],
        recipe=head_recipe(scheme, True),
        generation_calls=1,
        generation_rows=3,
        generation_hashes=[["a" * 64, "b" * 64]],
        generation_logits=3 * N,
        logits=16 * N,
        offline_max_error=0,
        generation_bf16_top1=2,
        generation_bf16_top5=10,
        generation_bf16_cosine=0.99,
        text=["Paris", "42", "北京"],
        replays={"4": 1} if graph else {},
        timing_ms=[dict(bf16=0.2, online=0.1) for _ in range(12)],
        backbone={f"model.layers.{i}.{p}": method for p in PACKED for i in range(36)},
    )
    return trial, load


@pytest.mark.parametrize("scheme", ["int8", "mxfp8"])
@pytest.mark.parametrize("graph", [True, False])
def test_expected_joint_bytes(scheme, graph):
    from tools.profiling.compare_joint_lm_head import validate

    t, load = make_joint(scheme, graph)
    r = validate(t, load, scheme, graph)
    assert r["head_bytes"] == 151936 * (4096 + (8 if scheme == "int8" else 128))
    assert r["paired_ratio"] == 0.5 and r["checked"] == 3 * 151936


@pytest.mark.parametrize(
    "key",
    [
        "storage",
        "backbone",
        "other",
        "recipe",
        "replays",
        "hash",
        "score",
        "serial",
        "text",
        "negative",
        "missing",
        "target_bytes",
        "derived_scale_bytes",
        "converted",
        "failed",
    ],
)
def test_joint_rejects_mismatch(key):
    from tools.profiling.compare_joint_lm_head import validate

    t, load = make_joint("int8", True)
    if key == "storage":
        del t["storage"]["weight_scale_fp32"]
    elif key == "backbone":
        t["backbone"].popitem()
    elif key == "other":
        t["backbone"][next(iter(t["backbone"]))] = "AscendOnlineLinearMethod"
    elif key == "recipe":
        t["recipe"].pop("linear")
    elif key == "replays":
        t["replays"] = {"4": 0}
    elif key == "hash":
        t["generation_hashes"][0][0] = "bad"
    elif key == "score":
        t["offline_max_error"] = 1e-6
    elif key == "serial":
        t["serial"] = True
    elif key == "text":
        t["text"] = []
    elif key == "negative":
        t["timing_ms"][2]["online"] = -0.1
    elif key == "missing":
        t["timing_ms"].pop()
    else:
        load[key] += 1
    with pytest.raises(ValueError):
        validate(t, load, "int8", True)


@pytest.mark.parametrize("fault", ["none", "missing", "duplicate", "no_pass", "reuse"])
def test_trace_extraction(tmp_path, fault):
    from tools.profiling.compare_joint_lm_head import extract_loads

    for i, name in enumerate(["int8-eager", "int8-graph", "mxfp8-eager", "mxfp8-graph"]):
        summary = f"(EngineCore pid={100 if fault == 'reuse' else 100 + i}) OQ_SUMMARY {{}}\n"
        if i == 3 and fault == "missing":
            summary = ""
        if i == 3 and fault == "duplicate":
            summary += summary
        (tmp_path / (name + ".log")).write_text(summary + ("" if fault == "no_pass" else "PASS trial\n"))
    if fault != "none":
        with pytest.raises(ValueError):
            extract_loads(tmp_path)
    else:
        assert len(extract_loads(tmp_path)) == 4
