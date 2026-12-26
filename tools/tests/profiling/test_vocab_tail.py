# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.profiling import compare_vocab_tail as checks
from tools.profiling.prepare_vocab_tail import ORIGINAL, TRIMMED, boundary
from tools.profiling.verify_online_lm_head import head_recipe
from tools.profiling.verify_tied_head import EMBED, REFUSAL, recipe, validate_source


def test_tokenizer_boundary():
    cfg = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096, vocab_size=ORIGINAL)
    tokens = dict(model={"vocab": {"test": 10}}, added_tokens=[{"id": TRIMMED - 1}])
    assert boundary(cfg, tokens, {"eos_token_id": [11, 12]}) == TRIMMED
    with pytest.raises(ValueError):
        boundary(cfg, tokens, {"eos_token_id": [11, TRIMMED]})
    tokens["added_tokens"].append({"id": TRIMMED})
    with pytest.raises(ValueError):
        boundary(cfg, tokens, {})


def test_tied_checkpoint():
    cfg = dict(
        model_type="qwen3_5",
        tie_word_embeddings=True,
        text_config=dict(num_hidden_layers=24, hidden_size=2048, vocab_size=248320, tie_word_embeddings=True),
    )
    validate_source(cfg, {EMBED: "x"})
    with pytest.raises(ValueError):
        validate_source(cfg, {EMBED: "x", "lm_head.weight": "y"})
    with pytest.raises(ValueError):
        validate_source(cfg, {})


@pytest.mark.parametrize("mode", ["tied-target", "tied-reject"])
@pytest.mark.parametrize("scheme", checks.SCHEMES)
def test_refusal(mode, scheme):
    load = dict(status="error", error_type="ValueError", targets=1, converted=0, source_bytes=0)
    d = dict(scheme=scheme, mode=mode, config=recipe(scheme, mode), refusal=REFUSAL, loads=[load], card="2")
    assert checks.tied(d)["rejected"]
    for key, v in [("converted", 1), ("status", "ok"), ("source_bytes", 128), ("error_type", "RuntimeError")]:
        with pytest.raises(ValueError):
            checks.tied(dict(d, loads=[dict(load, **{key: v})]))


def test_bf16_control():
    d = dict(
        scheme="bf16",
        mode="tied-base",
        config=None,
        shared=True,
        shape=[248320, 2048],
        digest="f" * 64,
        method="UnquantizedEmbeddingMethod",
        ids=[[10] * 8] * 3,
        loads=[],
        selected={},
        card="3",
    )
    assert checks.tied(d)["tokens"] == 24
    for key, v in [
        ("shared", False),
        ("shape", [1, 2]),
        ("digest", ""),
        ("ids", [[248320] * 8] * 3),
        ("selected", {"lm_head": "test"}),
    ]:
        with pytest.raises(ValueError):
            checks.tied(dict(d, **{key: v}))


@pytest.fixture
def tail(monkeypatch):
    monkeypatch.setattr(checks, "validate_backbone", lambda *args: None)
    source = ["1" * 64, "2" * 64]
    ranks = []
    for i, pad in enumerate((0, 11)):
        ranks.append(
            dict(
                rank=i,
                vocab=TRIMMED,
                scheme="int8",
                name="lm_head",
                graph=True,
                partition=75840,
                span=[i * 75840, (i + 1) * 75840 - pad],
                shape=[75840 - pad, 4096],
                replays={"2": 1},
                generation_rows=1,
                generation_calls=1,
                generation_logits=75840 - pad,
                local=[source[i]],
                hidden=["4" * 64],
                gathered=[source],
                offline_max_error=0,
                padded_rows=pad,
                zero_scores=pad,
                bias_scores=75840,
                source_digest=source[i],
                backbone={},
            )
        )
    result = dict(
        ranks=ranks,
        recipe=head_recipe("int8", True),
        text=["Paris", "42", "北京"],
        cards=["0", "1"],
        serial=False,
        checked=TRIMMED,
    )
    loads = [
        dict(
            rank=i,
            converted=145,
            targets=145,
            status="ok",
            error_type=None,
            source_bytes=10,
            target_bytes=5,
            failed=0,
            stats_errors=0,
        )
        for i in range(2)
    ]
    return dict(scheme="int8", graph=True, result=result, loads=loads), source


@pytest.mark.parametrize(
    "k,v",
    [
        ("span", [75840, 151680]),
        ("zero_scores", 10),
        ("bias_scores", 0),
        ("padded_rows", 12),
        ("source_digest", "3" * 64),
        ("gathered", [["2" * 64, "1" * 64]]),
        ("offline_max_error", 0.001),
        ("generation_logits", 75840),
        ("shape", [75840, 4096]),
        ("replays", {}),
    ],
)
def test_padded_evidence(tail, k, v):
    data, source = tail
    assert checks.padded(data, source)[1]["padded_rows"] == 11
    data["result"]["ranks"][1][k] = v
    with pytest.raises(ValueError):
        checks.padded(data, source)


def test_gather_only_on_rank_zero(tail):
    data, source = tail
    data["result"]["ranks"][1]["gathered"] = [None]
    assert len(checks.padded(data, source)) == 2
    data["result"]["ranks"][0]["gathered"] = [None]
    with pytest.raises(ValueError):
        checks.padded(data, source)
