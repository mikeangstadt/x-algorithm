# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests that action index constants in run_pipeline.py match the canonical
ACTIONS list in runners.py.

These tests exist because a previous bug had all six IDX_* constants pointing
at the wrong positions in the ACTIONS list, causing the ranking pipeline to
score posts using entirely wrong engagement signals (e.g. click_score was
used where reply_score was intended).  The tests below are the regression
guard against that class of error.

The test is intentionally self-contained (no jax/haiku imports) so it runs
in any CI environment.  It extracts constants from the source files via regex
to avoid importing the heavy ML stack.
"""

import re
from pathlib import Path

import numpy as np
import pytest

# ── Extract constants from source without importing (avoids jax/haiku) ──

_PHOENIX_DIR = Path(__file__).parent


def _extract_actions_list() -> list[str]:
    """Parse the ACTIONS list from runners.py source text."""
    src = (_PHOENIX_DIR / "runners.py").read_text()
    # Match the ACTIONS: List[str] = [ ... ] block
    m = re.search(r"^ACTIONS\s*(?::.*?)?\s*=\s*\[(.*?)\]", src, re.DOTALL | re.MULTILINE)
    assert m, "Could not find ACTIONS list in runners.py"
    return re.findall(r'"([^"]+)"', m.group(1))


def _extract_pipeline_indices() -> dict[str, int]:
    """Parse IDX_* constants from run_pipeline.py source text."""
    src = (_PHOENIX_DIR / "run_pipeline.py").read_text()
    return {
        name: int(val)
        for name, val in re.findall(r"^(IDX_\w+)\s*=\s*(\d+)", src, re.MULTILINE)
    }


def _extract_ranking_output_field_indices() -> dict[str, int]:
    """Parse the probs[:,:,N] assignments in RankingOutput construction."""
    src = (_PHOENIX_DIR / "runners.py").read_text()
    return {
        field: int(idx)
        for field, idx in re.findall(
            r"(p_\w+)=probs\[:,\s*:,\s*(\d+)\]", src
        )
    }


ACTIONS = _extract_actions_list()
PIPELINE_INDICES = _extract_pipeline_indices()
RANKING_OUTPUT_FIELDS = _extract_ranking_output_field_indices()

# ── Canonical expected mapping ──────────────────────────────────────────

EXPECTED = {
    "IDX_FAV":   ("favorite_score",  0),
    "IDX_REPLY": ("reply_score",     1),
    "IDX_RT":    ("repost_score",    2),
    "IDX_VQV":   ("vqv_score",       6),
    "IDX_DWELL": ("dwell_score",    10),
    "IDX_QUOTE": ("quote_score",    11),
}


class TestActionIndexMapping:
    """Verify that every IDX_* constant points at the correct ACTIONS entry."""

    @pytest.mark.parametrize("name, expected", EXPECTED.items())
    def test_index_matches_actions_list(self, name, expected):
        """Each IDX_* must resolve to the correct action name in ACTIONS."""
        action_name, canonical_index = expected
        pipeline_index = PIPELINE_INDICES[name]

        assert pipeline_index == canonical_index, (
            f"{name} = {pipeline_index} but ACTIONS[{canonical_index}] = "
            f"'{action_name}'; pipeline would read ACTIONS[{pipeline_index}] = "
            f"'{ACTIONS[pipeline_index]}' instead"
        )
        assert ACTIONS[pipeline_index] == action_name, (
            f"ACTIONS[{pipeline_index}] = '{ACTIONS[pipeline_index]}', "
            f"expected '{action_name}'"
        )

    def test_no_duplicate_indices(self):
        """All IDX_* constants must point at distinct action slots."""
        indices = list(PIPELINE_INDICES.values())
        assert len(indices) == len(set(indices)), (
            f"Duplicate action indices: {indices}"
        )

    def test_all_indices_in_bounds(self):
        """Every IDX_* must be a valid index into ACTIONS."""
        for name, idx in PIPELINE_INDICES.items():
            assert 0 <= idx < len(ACTIONS), (
                f"{name} = {idx} is out of range [0, {len(ACTIONS)})"
            )


class TestRankingOutputFieldOrder:
    """Verify that RankingOutput fields align with the ACTIONS list.

    RankingOutput (runners.py) assigns probs[:,:,i] to named fields.
    If someone reorders ACTIONS without updating RankingOutput, the
    named fields silently carry wrong probabilities.
    """

    @pytest.mark.parametrize("field, idx", _extract_ranking_output_field_indices().items())
    def test_field_matches_actions(self, field, idx):
        """RankingOutput field 'p_<action>' must match ACTIONS[idx]."""
        expected_action = field.removeprefix("p_")
        assert ACTIONS[idx] == expected_action, (
            f"RankingOutput.{field} is assigned probs[:,:,{idx}] but "
            f"ACTIONS[{idx}] = '{ACTIONS[idx]}', expected '{expected_action}'"
        )

    def test_ranking_output_covers_all_probability_actions(self):
        """RankingOutput should have a p_* field for every action except continuous ones."""
        # dwell_time (index 18) is a continuous action, not a probability field
        prob_actions = ACTIONS[:18]
        for i, action in enumerate(prob_actions):
            field = f"p_{action}"
            assert field in RANKING_OUTPUT_FIELDS, (
                f"ACTIONS[{i}] = '{action}' has no matching "
                f"RankingOutput.{field} field"
            )


class TestWeightedScoreComputation:
    """Verify the weighted score formula uses the correct action columns.

    Reproduces the computation from run_pipeline.py lines 355-360 and
    asserts it reads the intended action probabilities, not misaligned ones.
    """

    def test_weighted_score_uses_correct_columns(self):
        """Weighted score must combine fav, reply, repost, dwell — not other actions."""
        num_actions = len(ACTIONS)
        num_candidates = 5

        # Build a probs array where each action column has a unique sentinel
        # value so we can verify which columns the formula actually reads.
        probs = np.zeros((num_candidates, num_actions), dtype=np.float32)
        for i in range(num_actions):
            probs[:, i] = (i + 1) * 0.01  # action 0 -> 0.01, action 1 -> 0.02, ...

        IDX_FAV = PIPELINE_INDICES["IDX_FAV"]
        IDX_REPLY = PIPELINE_INDICES["IDX_REPLY"]
        IDX_RT = PIPELINE_INDICES["IDX_RT"]
        IDX_DWELL = PIPELINE_INDICES["IDX_DWELL"]

        weighted = (
            probs[:, IDX_FAV] * 1.0
            + probs[:, IDX_REPLY] * 0.5
            + probs[:, IDX_RT] * 0.3
            + probs[:, IDX_DWELL] * 0.2
        )

        # Expected: fav(idx=0)=0.01, reply(idx=1)=0.02, repost(idx=2)=0.03, dwell(idx=10)=0.11
        expected = 0.01 * 1.0 + 0.02 * 0.5 + 0.03 * 0.3 + 0.11 * 0.2
        np.testing.assert_allclose(weighted[0], expected, atol=1e-6)

    def test_weighted_score_differentiates_actions(self):
        """If only one action is hot, it should only affect the right weight."""
        num_actions = len(ACTIONS)

        # Candidate where ONLY favorite_score is 1.0, everything else is 0
        probs_fav_only = np.zeros((1, num_actions), dtype=np.float32)
        probs_fav_only[0, PIPELINE_INDICES["IDX_FAV"]] = 1.0

        # Candidate where ONLY reply_score is 1.0
        probs_reply_only = np.zeros((1, num_actions), dtype=np.float32)
        probs_reply_only[0, PIPELINE_INDICES["IDX_REPLY"]] = 1.0

        def compute_weighted(p):
            return (
                p[:, PIPELINE_INDICES["IDX_FAV"]] * 1.0
                + p[:, PIPELINE_INDICES["IDX_REPLY"]] * 0.5
                + p[:, PIPELINE_INDICES["IDX_RT"]] * 0.3
                + p[:, PIPELINE_INDICES["IDX_DWELL"]] * 0.2
            )

        score_fav = compute_weighted(probs_fav_only)[0]
        score_reply = compute_weighted(probs_reply_only)[0]

        assert score_fav == pytest.approx(1.0), "Fav-only should produce weight 1.0"
        assert score_reply == pytest.approx(0.5), "Reply-only should produce weight 0.5"
        assert score_fav > score_reply, "Fav (weight 1.0) should rank above reply (weight 0.5)"

    def test_old_buggy_indices_would_fail(self):
        """Demonstrate that the old indices read wrong action columns.

        The original bug had: IDX_FAV=1, IDX_REPLY=4, IDX_QUOTE=5,
        IDX_RT=6, IDX_DWELL=11, IDX_VQV=13.
        """
        old_indices = {
            "IDX_FAV": 1,    # was reading reply_score instead of favorite_score
            "IDX_REPLY": 4,  # was reading click_score instead of reply_score
            "IDX_RT": 6,     # was reading vqv_score instead of repost_score
            "IDX_DWELL": 11, # was reading quote_score instead of dwell_score
            "IDX_QUOTE": 5,  # was reading profile_click_score instead of quote_score
            "IDX_VQV": 13,   # was reading follow_author_score instead of vqv_score
        }

        # Verify the old indices pointed at wrong action names
        assert ACTIONS[old_indices["IDX_FAV"]] != "favorite_score"
        assert ACTIONS[old_indices["IDX_REPLY"]] != "reply_score"
        assert ACTIONS[old_indices["IDX_RT"]] != "repost_score"
        assert ACTIONS[old_indices["IDX_DWELL"]] != "dwell_score"
        assert ACTIONS[old_indices["IDX_QUOTE"]] != "quote_score"
        assert ACTIONS[old_indices["IDX_VQV"]] != "vqv_score"

        # Verify what they actually were reading
        assert ACTIONS[old_indices["IDX_FAV"]] == "reply_score"
        assert ACTIONS[old_indices["IDX_REPLY"]] == "click_score"
        assert ACTIONS[old_indices["IDX_RT"]] == "vqv_score"
        assert ACTIONS[old_indices["IDX_DWELL"]] == "quote_score"
        assert ACTIONS[old_indices["IDX_QUOTE"]] == "profile_click_score"
        assert ACTIONS[old_indices["IDX_VQV"]] == "follow_author_score"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
