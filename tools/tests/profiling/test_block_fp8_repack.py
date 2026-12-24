import json
from copy import deepcopy

import pytest

from tools.profiling.verify_block_fp8_repack import source_inventory, validate


def test_inventory_reads_fused_checkpoint_headers(tmp_path):
    cfg = {"quantization_config": {"activation_scheme": "dynamic", "weight_block_size": [128, 128]}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    header = {}
    for proj in ("mlp.experts.0.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
        key = f"model.language_model.layers.0.{proj}.weight"
        header[key] = dict(dtype="F8_E4M3", shape=[128, 256])
        header[key + "_scale_inv"] = dict(dtype="BF16", shape=[1, 2])
    shard = "weights.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(header, shard)}))

    def write():
        raw = json.dumps(header).encode()
        (tmp_path / shard).write_bytes(len(raw).to_bytes(8, "little") + raw)

    write()
    inventory = source_inventory(tmp_path)
    assert inventory["elements"] == {
        "language_model.model.layers.0.self_attn.qkv_proj": 3 * 128 * 256,
        "language_model.model.layers.0.mlp.experts": 128 * 256,
    }
    assert inventory["scale_types"] == {"BF16": 4}
    header[key + "_scale_inv"]["shape"] = [1, 1]
    write()
    with pytest.raises(AssertionError):
        source_inventory(tmp_path)
    del header[key + "_scale_inv"]
    write()
    with pytest.raises(AssertionError):
        source_inventory(tmp_path)


def sample(mode):
    mx = mode != "native"
    rows = {
        key: dict(kind=key, native=not mx, mx=mx, source=32, converted=32 if mx else 0) for key in ("linear", "moe")
    }
    digests = {}
    if mx:
        for stem in ("linear.weight", "moe.routed_experts.w13_weight", "moe.routed_experts.w2_weight"):
            digests[stem] = ["torch.float8_e4m3fn", [32], "weight"]
            digests[stem + "_scale"] = ["torch.uint8", [1], "scale"]
    targets = {key: ["existing_repack", "mxfp8", None] for key in rows} if mode == "explicit" else {}
    return dict(
        mode=mode,
        model="sample",
        inventory={"elements": {"linear": 32, "moe": 32}},
        online=[],
        targets=targets,
        rows=rows,
        digests=digests,
        tokens=[[1], [2], [3], [4]],
    )


def test_validate_all_modes():
    baseline = sample("default")
    validate(baseline)
    validate(sample("explicit"), baseline)
    native = sample("native")
    validate(native)
    native["rows"]["moe"]["converted"] = 32
    with pytest.raises(AssertionError):
        validate(native)


def test_mixed_only_uses_meta_for_checkpoint_bf16():
    baseline = sample("default")
    qkv = "language_model.model.layers.0.linear_attn.in_proj_qkvz"
    ba = "language_model.model.layers.0.linear_attn.in_proj_ba"
    baseline["rows"][qkv] = baseline["rows"].pop("linear")
    inventory = baseline["inventory"]["elements"]
    inventory[qkv] = inventory.pop("linear")
    for suffix in [".weight", ".weight_scale"]:
        baseline["digests"][qkv + suffix] = baseline["digests"].pop("linear" + suffix)
    mixed = deepcopy(baseline)
    mixed.update(mode="mixed", online=[ba], targets={k: ["existing_repack", "mxfp8", None] for k in baseline["rows"]})
    mixed["targets"][ba] = ["linear", "mxfp8", None]
    validate(mixed, baseline)
    mixed["online"].append(qkv)
    with pytest.raises(AssertionError):
        validate(mixed, baseline)


@pytest.mark.parametrize(
    "error", ["double", "missing", "source", "digest", "fallback", "token", "meta", "wrong_target"]
)
def test_reject_inconsistent_repack(error):
    result = deepcopy(sample("explicit"))
    if error == "double":
        result["rows"]["moe"]["converted"] *= 2
    elif error == "missing":
        del result["targets"]["moe"]
    elif error == "source":
        result["inventory"]["elements"]["linear"] += 1
    elif error == "digest":
        result["digests"]["linear.weight_scale"][-1] = "changed"
    elif error == "fallback":
        result["rows"]["linear"].update(mx=False, converted=0)
    elif error == "token":
        result["tokens"][0] = [5]
    elif error == "meta":
        result["online"] = ["linear"]
    elif error == "wrong_target":
        result["targets"]["moe"][0] = "moe"
    with pytest.raises(AssertionError):
        validate(result, sample("default"))
