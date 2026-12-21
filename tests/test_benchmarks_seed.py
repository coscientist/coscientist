from __future__ import annotations

from pathlib import Path

from coscientist.benchmarks import build_gate3_diagnostic_seed_suite
from coscientist.grader import TrustedGrader
from coscientist.provenance import validate_record_for_training


def test_gate3_seed_suite_provenance_and_locked_specs_compile(tmp_path: Path) -> None:
    cases = build_gate3_diagnostic_seed_suite()
    assert len(cases) == 6
    assert sum(1 for c in cases if c.ground_truth == "PROVED") == 3
    assert sum(1 for c in cases if c.ground_truth == "DISPROVED") == 3

    grader = TrustedGrader(spec_cache_dir=tmp_path / "seed_spec_cache")
    for case in cases:
        validate_record_for_training(case.provenance, require_apache_clean=True)
        prep = grader.prepare_locked_spec(case.spec)
        assert prep.error is None, f"Spec {case.spec.problem_id} failed: {prep.error}"
        assert prep.spec_olean.is_file()
