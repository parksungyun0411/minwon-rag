"""짝지은 부트스트랩: 알려진 경우와, 커밋된 보고서가 커밋된 원자료에서 다시 나오는지."""

from pathlib import Path

import pytest
from rag_eval.types import read_jsonl

from minwon_rag.bootstrap import comparisons, paired_bootstrap, render_bootstrap_report
from minwon_rag.pipeline import MatrixConfig

ROOT = Path(__file__).parent.parent


def test_paired_bootstrap_known_cases():
    # 모든 질의에서 차이가 같으면 다시 뽑아도 같은 값이다
    assert paired_bootstrap([0.5, 1.0], [0.25, 0.75], n_boot=100) == (0.25, 0.25, 0.25)
    # 차이가 +1 한 건, -1 한 건이면 평균 0, 재표본 평균은 -1, 0, 1 뿐이라 구간은 [-1, 1]
    assert paired_bootstrap([1, 0], [0, 1], n_boot=1000) == (0.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_comparisons_cover_baseline_and_one_part_removed():
    pairs = comparisons(MatrixConfig.load(ROOT / "configs" / "matrix.yaml"))
    assert len(pairs) == len(set(pairs)) == 9
    assert pairs[-3:] == [
        ("hybrid-bge-m3", "dense-bge-m3"),
        ("hybrid-kure-rerank", "hybrid-kure"),
        ("hybrid-bge-m3-rerank", "hybrid-bge-m3"),
    ]


def test_committed_report_matches_committed_results(tmp_path):
    rows = list(read_jsonl(ROOT / "results" / "per_query.jsonl"))
    cfg = MatrixConfig.load(ROOT / "configs" / "matrix.yaml")
    path = render_bootstrap_report(rows, cfg, tmp_path)
    committed = ROOT / "reports" / "bootstrap.md"
    assert path.read_text(encoding="utf-8") == committed.read_text(encoding="utf-8")
