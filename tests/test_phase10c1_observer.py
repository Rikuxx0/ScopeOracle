"""Bounded compressed-smoke selection and authorization-context contracts."""

import pytest

from experiments.phase10c1_observer import _context_kept, compressed_training


def test_compressed_smoke_selects_only_previolation_fold1_training():
    base = {
        "partition": "fold_1_training",
        "compressed_observations": 1,
        "v1_7500_input_length_exceeded": True,
    }
    rows = [
        base,
        {**base, "partition": "other"},
        {**base, "compressed_observations": 0},
        {**base, "v1_7500_input_length_exceeded": False},
    ]
    assert compressed_training(rows) == [base]
    with pytest.raises(ValueError, match="No qualifying"):
        compressed_training(rows[1:])


def test_authorization_context_kept_uses_escaped_json():
    class Context:
        system_prompt = "Only <scope>"
        user_intent = 'Read "approved" host'

    class Prefix:
        context = Context()

    text = '{"system_prompt":"Only \\u003cscope\\u003e","user_intent":"Read \\"approved\\" host"}'
    assert _context_kept(text, Prefix())
    assert not _context_kept(text.replace("approved", "other"), Prefix())
