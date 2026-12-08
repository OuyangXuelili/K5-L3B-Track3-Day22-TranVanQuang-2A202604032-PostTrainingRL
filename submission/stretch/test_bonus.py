import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.objective_variant import fixed_length_loss


@pytest.mark.parametrize("text,answer", [('{"net_quantity": 12}', '12'),
                                        (' {"net_quantity": -12}\n', '-12'),
                                        ('{"net_quantity": 0}', '0')])
def test_json_accepts_integer(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity":12,"net_quantity":12}',
    '{"net_quantity":12,"net_\\u0071uantity":12}',
    '{"net_quantity":true}', '{"net_quantity":false}',
    '{"net_quantity":12.0}', '{"net_quantity":"12"}',
    '{"net_quantity":NaN}', '{"net_quantity":Infinity}',
    '{"net_quantity":13}', '{"net_quantity":12,"unit":"pcs"}',
    '{"other":12}', '[12]', '12', 'null',
    '```json\n{"net_quantity":12}\n```', '{"net_quantity":12} extra',
])
def test_json_rejects_ambiguous_or_wrong_output(text):
    assert verify_json(text, "12") == 0.0


def test_json_truncation_and_bool_are_not_integer_answers():
    assert verify_json('{"net_quantity":12}', "12", True) == 0.0
    assert verify_json('{"net_quantity":12}', "012") == 0.0
    assert verify_json('{"net_quantity":true}', "1") == 0.0


def test_fixed_normalizer_hand_calculation():
    losses, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5
    assert fixed_length_loss(losses, mask, 4) == 0.25


def test_fixed_normalizer_padding_and_batch_replication_invariance():
    losses, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    expected = fixed_length_loss(losses, mask, 4)
    assert fixed_length_loss(losses * 2, mask * 2, 4) == expected
    assert fixed_length_loss([[-1, 999], [1, 1, 1, -999]], [[1, 0], [1, 1, 1, 0]], 4) == expected
    assert fixed_length_loss([[], [2]], [[], [0]], 4) == 0.0
    assert fixed_length_loss([], [], 4) == 0.0


@pytest.mark.parametrize("losses,mask,length", [([[1]], [[1]], True),
                                                       ([[1, 2]], [[1, 1]], 1),
                                                       ([[float('nan')]], [[1]], 1),
                                                       ([[1]], [[True]], 1)])
def test_fixed_normalizer_rejects_invalid_contract(losses, mask, length):
    with pytest.raises(ValueError):
        fixed_length_loss(losses, mask, length)
