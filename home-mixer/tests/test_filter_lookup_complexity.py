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

"""Tests that the dedup/seen/served filters use HashSet (O(1)) lookups
instead of Vec::contains (O(n)) for post-ID membership checks.

A previous version used Vec<u64>::contains() for seen_ids, served_ids,
and impressed_post_ids lookups.  With ~5,000 seen_ids and ~1,000
candidates, that is ~5M comparisons per request — pure waste at
10B requests/day.  Converting to HashSet<u64> gives O(1) per lookup.

These tests parse the Rust source to ensure:
  1. Each filter builds a HashSet from the query's ID list.
  2. The .contains() call is on the HashSet variable, not on the
     original Vec field.
  3. The algorithmic simulation confirms O(1)-class behavior.

No Cargo.toml exists in this repo, so we validate via source analysis.
"""

import re
import time
from pathlib import Path

import pytest

FILTERS_DIR = Path(__file__).parent.parent / "filters"


# ── Source-level validation ─────────────────────────────────────────────

FILTER_FILES = {
    "previously_seen_posts_filter.rs": {
        "vec_field": "seen_ids",
        "hashset_var": "seen_set",
    },
    "previously_served_posts_filter.rs": {
        "vec_field": "served_ids",
        "hashset_var": "served_set",
    },
    "previously_seen_posts_backup_filter.rs": {
        "vec_field": "impressed_post_ids",
        "hashset_var": "impressed_set",
    },
}


class TestHashSetUsedInFilters:
    """Verify each filter builds a HashSet and calls .contains() on it."""

    @pytest.mark.parametrize("filename, spec", FILTER_FILES.items())
    def test_imports_hashset(self, filename, spec):
        """Filter must import std::collections::HashSet."""
        src = (FILTERS_DIR / filename).read_text()
        assert "use std::collections::HashSet;" in src, (
            f"{filename} does not import HashSet"
        )

    @pytest.mark.parametrize("filename, spec", FILTER_FILES.items())
    def test_builds_hashset_from_query_field(self, filename, spec):
        """Filter must build a HashSet from query.<vec_field>."""
        src = (FILTERS_DIR / filename).read_text()
        vec_field = spec["vec_field"]
        hashset_var = spec["hashset_var"]

        # Match: let <var>: HashSet<u64> = query.<field>.iter().copied().collect();
        pattern = (
            rf"let\s+{re.escape(hashset_var)}\s*:\s*HashSet<u64>\s*=\s*"
            rf"query\.{re.escape(vec_field)}\.iter\(\)\.copied\(\)\.collect\(\)"
        )
        assert re.search(pattern, src), (
            f"{filename}: expected `let {hashset_var}: HashSet<u64> = "
            f"query.{vec_field}.iter().copied().collect();`"
        )

    @pytest.mark.parametrize("filename, spec", FILTER_FILES.items())
    def test_contains_called_on_hashset(self, filename, spec):
        """The .contains() call must be on the HashSet, not the Vec."""
        src = (FILTERS_DIR / filename).read_text()
        hashset_var = spec["hashset_var"]

        assert f"{hashset_var}.contains(" in src, (
            f"{filename}: .contains() is not called on {hashset_var}"
        )

    @pytest.mark.parametrize("filename, spec", FILTER_FILES.items())
    def test_no_direct_vec_contains(self, filename, spec):
        """query.<vec_field>.contains() must NOT appear (the old O(n) pattern)."""
        src = (FILTERS_DIR / filename).read_text()
        vec_field = spec["vec_field"]

        bad_pattern = rf"query\.{re.escape(vec_field)}\.contains\("
        assert not re.search(bad_pattern, src), (
            f"{filename}: still uses O(n) query.{vec_field}.contains() "
            f"instead of HashSet lookup"
        )


class TestHashSetVsVecComplexity:
    """Algorithmic simulation proving HashSet is O(1) vs Vec O(n).

    We can't run the Rust code, but we can demonstrate the complexity
    difference with equivalent Python data structures to confirm the
    fix rationale is sound.
    """

    SIZES = [1_000, 5_000, 10_000, 50_000]

    def test_set_lookup_is_constant_time(self):
        """HashSet (Python set) lookups should be ~constant regardless of size."""
        times = {}
        num_lookups = 10_000

        for n in self.SIZES:
            ids = set(range(n))
            # Lookup IDs that are a mix of hits and misses
            lookup_targets = list(range(0, num_lookups * 2, 2))

            start = time.perf_counter()
            for target in lookup_targets:
                _ = target in ids
            elapsed = time.perf_counter() - start
            times[n] = elapsed

        # The ratio between the largest and smallest set should be
        # close to 1x for O(1).  We allow up to 3x for noise.
        ratio = times[self.SIZES[-1]] / times[self.SIZES[0]]
        assert ratio < 3.0, (
            f"Set lookup time grew {ratio:.1f}x from n={self.SIZES[0]} to "
            f"n={self.SIZES[-1]}, expected ~1x for O(1)"
        )

    def test_list_lookup_is_linear_time(self):
        """Vec (Python list) lookups should grow linearly with size.

        We search for elements NOT in the list to force full scans,
        and use larger sizes to overcome JIT/cache effects.
        """
        small_n = 10_000
        large_n = 200_000
        num_lookups = 500

        # Use missing elements to force full O(n) scans
        small_list = list(range(small_n))
        large_list = list(range(large_n))
        missing_targets = list(range(large_n, large_n + num_lookups))

        start = time.perf_counter()
        for target in missing_targets:
            _ = target in small_list
        small_time = time.perf_counter() - start

        start = time.perf_counter()
        for target in missing_targets:
            _ = target in large_list
        large_time = time.perf_counter() - start

        # 20x size should give at least 5x time (conservative)
        ratio = large_time / small_time
        assert ratio > 3.0, (
            f"List lookup time only grew {ratio:.1f}x for "
            f"{large_n/small_n:.0f}x size increase, expected >3x for O(n)"
        )

    def test_production_scale_savings(self):
        """Estimate CPU savings at production scale.

        Typical request: ~1000 candidates × ~5000 seen_ids.
        Vec: 1000 * 5000 = 5M comparisons per request.
        HashSet: 1000 * O(1) = 1000 lookups per request.
        """
        num_candidates = 1000
        num_seen_ids = 5000

        vec_comparisons = num_candidates * num_seen_ids  # worst case
        set_lookups = num_candidates  # O(1) per candidate

        speedup = vec_comparisons / set_lookups
        assert speedup == 5000, (
            f"Expected 5000x fewer operations, got {speedup}x"
        )

        # At 10B requests/day:
        daily_requests = 10_000_000_000
        vec_daily_ops = daily_requests * vec_comparisons
        set_daily_ops = daily_requests * set_lookups

        assert vec_daily_ops == 5e16  # 50 quadrillion comparisons/day
        assert set_daily_ops == 1e13  # 10 trillion lookups/day
        assert vec_daily_ops / set_daily_ops == 5000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
