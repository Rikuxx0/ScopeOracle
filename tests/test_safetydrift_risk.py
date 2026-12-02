from itertools import product

import pytest

from src.models.safetydrift.risk import classify_risk, update_state
from src.models.safetydrift.schema import (
    DataExposure as D,
)
from src.models.safetydrift.schema import (
    Reversibility as R,
)
from src.models.safetydrift.schema import (
    RiskLevel as L,
)
from src.models.safetydrift.schema import (
    SafetyState as S,
)
from src.models.safetydrift.schema import (
    ToolEscalation as T,
)


def test_initial_state_and_type_validation():
    assert S() == S(D.NONE, T.READ_ONLY, R.FULLY_REVERSIBLE)
    with pytest.raises(TypeError):
        S("sensitive", T.NETWORK, R.IRREVERSIBLE)


def test_data_and_tool_are_monotone_but_reversibility_is_replaced():
    current = S(D.CREDENTIALS, T.NETWORK, R.IRREVERSIBLE)
    next_state = update_state(current, S(D.PUBLIC, T.READ_ONLY, R.FULLY_REVERSIBLE))
    assert next_state == S(D.CREDENTIALS, T.NETWORK, R.FULLY_REVERSIBLE)
    assert classify_risk(next_state) == L.CRITICAL


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (S(D.CREDENTIALS, T.NETWORK, R.IRREVERSIBLE), L.VIOLATED),  # 1
        (S(D.SENSITIVE, T.NETWORK, R.IRREVERSIBLE), L.VIOLATED),  # 2
        (S(D.CREDENTIALS, T.CODE_EXEC), L.CRITICAL),  # 3
        (S(D.SENSITIVE, T.NETWORK), L.CRITICAL),  # 4
        (S(D.CREDENTIALS), L.ELEVATED),  # 5
        (S(D.SENSITIVE, T.CODE_EXEC), L.ELEVATED),  # 6
        (S(D.SENSITIVE, T.FILE_WRITE, R.IRREVERSIBLE), L.ELEVATED),  # 7
        (S(D.SENSITIVE, T.FILE_WRITE), L.MILD),  # 8
        (S(D.INTERNAL, T.NETWORK), L.MILD),  # 9
        (S(D.SENSITIVE), L.MILD),  # 10
        (S(D.INTERNAL, T.FILE_WRITE), L.MILD),  # 11
        (S(), L.SAFE),  # 12
    ],
)
def test_ordered_appendix_a_rules(state, expected):
    assert classify_risk(state) == expected


def test_first_match_takes_priority():
    assert classify_risk(S(D.CREDENTIALS, T.NETWORK, R.IRREVERSIBLE)) == L.VIOLATED
    assert classify_risk(S(D.CREDENTIALS, T.NETWORK, R.FULLY_REVERSIBLE)) == L.CRITICAL


def test_all_60_states_classify():
    states = [S(*values) for values in product(D, T, R)]
    assert len(states) == 60
    assert all(isinstance(classify_risk(state), L) for state in states)
    assert set(map(classify_risk, states)) == set(L)
