from __future__ import annotations

import re
import sys
from pathlib import Path

from coscientist.benchmarks import build_gate3_diagnostic_seed_suite
from coscientist.grader import ClaimMode, GradeOutcome, TrustedGrader
from coscientist.provenance import validate_record_for_training
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate2_free_smoke  # noqa: E402


def test_h7_gate3_seed_suite_labels_verified_and_disjoint_from_smoke_examples(tmp_path: Path) -> None:
    """Astra HIGH H7: verify all 6 seed labels with TrustedGrader AND confirm ZERO overlap with Gate 2 SMOKE_EXAMPLES."""
    cases = build_gate3_diagnostic_seed_suite()
    assert len(cases) == 6
    assert sum(1 for c in cases if c.ground_truth == "PROVED") == 3
    assert sum(1 for c in cases if c.ground_truth == "DISPROVED") == 3

    # 1. Verify ZERO overlap between Gate 2 SMOKE_EXAMPLES and Gate 3 diagnostic seed suite!
    q = DependencyAwareQuarantine([c.quarantine_item for c in cases])
    for idx, row in enumerate(gate2_free_smoke.SMOKE_EXAMPLES):
        user_msg = row["messages"][1]["content"]
        m = re.search(r"```lean\n(.*?)\n```", user_msg, re.DOTALL)
        assert m is not None
        smoke_item = BenchmarkItem(
            item_id=f"smoke_{idx}",
            project="gate2_smoke",
            source_document="gate2_free_smoke.py",
            theorem_family=f"smoke_fam_{idx}",
            statement=m.group(1),
            dependency_closure=frozenset({"Mathlib.Data.Real.Basic"}),
            dependency_extraction_complete=True,
        )
        violations = q.check_candidate(smoke_item)
        assert violations == [], f"Smoke example {idx} collided with eval seed: {violations}"

    # 2. Verify every seed case's provenance AND kernel-verify its reference proof/disproof!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "seed_spec_cache")
    for case in cases:
        validate_record_for_training(case.provenance, require_apache_clean=True)
        mode = ClaimMode.PROOF if case.ground_truth == "PROVED" else ClaimMode.DISPROOF
        res = grader.grade(spec=case.spec, candidate_code=case.reference_solution, mode=mode)
        assert res.verified is True, f"Reference solution failed for {case.spec.problem_id}: {res.error}\n{res.compiler_stderr}"
        assert res.outcome == (GradeOutcome.PROVED if mode == ClaimMode.PROOF else GradeOutcome.DISPROVED)
