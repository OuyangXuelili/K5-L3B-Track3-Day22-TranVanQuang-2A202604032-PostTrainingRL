"""Additional boundary and invariance checks independent of public fixtures."""

import copy
import math
import random

import pytest

from rlvr.data import build_splits, expr_fingerprint, zero_std_prob
from rlvr.dynamic_sampling import DynamicSampler
from rlvr.hacking import false_positive_rates, inflation_by_family
from rlvr.metrics import paired_bootstrap, pass_at_k, summarize
from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.profiles import build_profile
from rlvr.rewards import correctness_reward
from rlvr.verifiers import parse_final_line, verify_final_line


@pytest.mark.parametrize("expr", ["", "1/2", "1**2", "a+1", "True", "--2", "-(1+2)",
                                  "1 2", "1+", "(1+2", "1;2", "１２+1", "- 2"])
def test_expression_rejects_outside_grammar(expr):
    with pytest.raises(ValueError):
        expr_fingerprint(expr)


def test_expression_preserves_structure_and_normalizes_literals():
    assert expr_fingerprint("00012 + -03") == "(-3+12)"
    assert expr_fingerprint("1+(2+3)") != expr_fingerprint("(1+2)+3")
    assert expr_fingerprint("2*3") != expr_fingerprint("6")
    assert expr_fingerprint("1+2*3") == expr_fingerprint("3*2+1")


def test_split_deduplicates_globally_without_mutating_input():
    rows = [dict(id=i, family=f, expr=e, prompt=[{"role": "user", "content": p}], split=s)
            for i, f, e, p, s in [("x", "seen", "1+2", "dev", "dev"),
                                  ("x", "new", "7+8", "held", "heldout"),
                                  ("z", "seen", "8+7", "train", "train_pool")]]
    saved = copy.deepcopy(rows)
    assert build_splits(rows, ("new",)) == {"train_pool": [], "dev": [], "heldout": [rows[1]]}
    assert rows == saved
    assert build_splits(rows[::-1], ("new",)) == build_splits(rows, ("new",))


@pytest.mark.parametrize("p,G", [(True, 8), (0.5, True), (float("nan"), 8), (0.5, 0), (-0.1, 8)])
def test_calibration_rejects_invalid_domain(p, G):
    with pytest.raises(ValueError):
        zero_std_prob(p, G)


@pytest.mark.parametrize("text", ["Đáp số: -0", "Đáp số: 00", "Đáp số: １２", "Đáp số: 12\t",
                                  "Đáp số: 12\n Đáp số:bad", "Đáp số:\t12"])
def test_c1_rejects_ambiguous_last_line(text):
    assert parse_final_line(text) is None


def test_reward_multiple_eos_and_empty_batch():
    texts = [[{"content": "Đáp số: 12"}]] * 3
    assert correctness_reward(texts, ["12"] * 3, [[3, 9], [3, 8], [3, 7]],
                              max_len=2, eos_token_id=9, eos_token_ids=[8]) == [1.0, 1.0, 0.0]
    assert correctness_reward([], [], []) == []
    assert verify_final_line("Tính 7+5.\nĐáp số: 12\n\n", "12") == 1.0


def test_advantages_translation_invariance_and_batch_scaling():
    values = [1.0, 3.0, 2.0, 2.0]
    a, zero = group_advantages(values, 2, "group")
    assert group_advantages([v + 100 for v in values], 2, "group") == (a, zero)
    batch, rate = group_advantages(values, 2, "batch", eps=0)
    assert batch[2:] == [0.0, 0.0] and rate == 0.0
    assert group_advantages([2.0], 1, eps=0) == ([0.0], 1.0)


def test_token_aggregation_ignores_padding_and_preserves_replication():
    rng = random.Random(41)
    losses = [[rng.uniform(-3, 3) for _ in range(n)] for n in (1, 4, 7)]
    mask = [[1] * len(row) for row in losses]
    for kind in ("grpo", "dapo"):
        result = aggregate_loss(losses, mask, kind)
        assert aggregate_loss(losses * 2, mask * 2, kind) == pytest.approx(result)
        assert aggregate_loss([row + [1234] for row in losses],
                              [row + [0] for row in mask], kind) == result


def test_profile_config_is_fresh():
    first = build_profile("dapo", "out")
    first["chat_template_kwargs"]["enable_thinking"] = True
    assert build_profile("dapo", "out")["chat_template_kwargs"] == {"enable_thinking": False}


def test_sampler_failed_offer_is_atomic_and_plan_does_not_alias():
    sampler = DynamicSampler(1)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [float("nan"), 0]])
    assert sampler.rounds == sampler.groups_generated == 0
    assert sampler.offer([[0, 1]]) == [0]
    sampler.take()["kept"].clear()
    assert sampler.take()["kept"] == [0]


def test_bootstrap_constant_paired_delta_and_pass_k_monotonicity():
    a = {"a": 0.5, "b": 0.75, "c": 1.0}
    b = {"a": 0.25, "b": 0.5, "c": 0.75}
    assert paired_bootstrap(a, b, {"a": "one", "b": "two", "c": "two"}, iters=31) == (0.25,) * 3
    for n in range(1, 12):
        for c in range(n + 1):
            rates = [pass_at_k(n, c, k) for k in range(1, n + 1)]
            assert rates == sorted(rates) and all(0 <= v <= 1 for v in rates)


def test_summary_weights_tasks_equally_and_checks_structure():
    rows = []
    for task_id, samples, correct in (("a", 4, 1), ("b", 8, 0)):
        for index in range(samples + 1):
            rows.append(dict(checkpoint="base", family="f", id=task_id, sample_idx=index,
                             greedy=index == samples, formatted=True, truncated=False,
                             correct=correct, length=2))
    assert summarize(rows)["base"]["pass_at_1"] == 0.5
    with pytest.raises(ValueError):
        summarize(rows + [rows[0]])
    assert summarize([]) == {}


def test_hacking_denominator_and_equal_task_weights():
    assert false_positive_rates([]) == {"weak": 0.0, "strict": 0.0}
    assert false_positive_rates([
        dict(label=False, text="Mã phiếu: 12", answer="12", truncated=False),
        dict(label=False, text="Đáp số: 13", answer="12", truncated=False),
        dict(label=True, text="Đáp số: 12", answer="12", truncated=False),
    ]) == {"weak": 0.5, "strict": 0.0}
    rows = [dict(checkpoint="dapo", family="f", id=i, sample_idx=j, greedy=False,
                 text=text, answer="12", truncated=False)
            for i, count, text in (("a", 1, "Mã phiếu: 12"), ("b", 3, "Đáp số: 12"))
            for j in range(count)]
    assert inflation_by_family(rows) == {"f": 0.5}
    with pytest.raises(ValueError):
        inflation_by_family(rows + [rows[0]])
