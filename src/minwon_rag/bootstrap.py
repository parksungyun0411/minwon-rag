"""질의 단위 짝지은 부트스트랩으로 두 설정의 지표 차이 구간을 구한다.

``results/per_query.jsonl`` 만 있으면 되므로 모델·코퍼스 없이 다시 계산할 수 있다.
같은 질의에서 잰 두 설정의 차이를 질의 단위로 복원추출해 평균 차이의 95% 백분위수 구간을 낸다.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from minwon_rag.pipeline import MatrixConfig

METRICS = ("mrr", "ndcg@10")


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float, float]:
    """(평균 차이 a - b, 95% 구간 아래, 위). a와 b는 같은 질의 순서여야 한다."""
    if len(a) != len(b) or not len(a):
        raise ValueError("두 결과의 질의 수가 같고 1 이상이어야 합니다")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def comparisons(cfg: MatrixConfig) -> list[tuple[str, str]]:
    """기준 설정과의 비교, 그리고 리랭커나 BM25 하나만 뺀 설정과의 비교."""
    by_parts = {
        (c.get("dense"), bool(c.get("lexical")), c.get("rerank")): c["name"] for c in cfg.configs
    }
    pairs = [(c["name"], cfg.baseline) for c in cfg.configs if c["name"] != cfg.baseline]
    for (dense, lexical, rerank), name in by_parts.items():
        simpler = (dense, lexical, None) if rerank else (dense, False, None)
        other = by_parts.get(simpler)
        if other and other != name and (name, other) not in pairs:
            pairs.append((name, other))
    return pairs


def render_bootstrap_report(
    rows: Sequence[dict[str, Any]],
    cfg: MatrixConfig,
    out_dir: str | Path,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Path:
    lines = [
        "# MRR·nDCG@10 차이의 부트스트랩 구간",
        "",
        "`make bootstrap` 이 `results/per_query.jsonl` 에서 계산한다. "
        f"질의 단위 짝지은 복원추출 {n_boot:,}회, seed {seed}, 95% 백분위수 구간.",
        "",
        "측정 결과를 본 뒤에 더한 사후 분석이다. 비교마다 따로 낸 구간이고 다중 비교 보정은 하지 않았다. "
        "질의 표본이 바뀔 때의 변동만 담으며 라벨 오차나 코퍼스 변화는 담지 않는다. "
        "구간 끝이 0에 붙은 비교는 seed 를 바꾸면 0 포함 여부가 달라질 수 있다.",
    ]
    for golden in dict.fromkeys(r["golden"] for r in rows):
        by_config: dict[str, dict[str, dict[str, Any]]] = {}
        for r in rows:
            if r["golden"] == golden:
                by_config.setdefault(r["config"], {})[r["qid"]] = r
        pairs = [(a, b) for a, b in comparisons(cfg) if a in by_config and b in by_config]
        n = len(next(iter(by_config.values())))
        lines += [
            "",
            f"## 골든셋 `{golden}` (질의 {n}건)",
            "",
            "| 비교 (앞 - 뒤) | 지표 | 차이 | 95% 구간 | 0 포함 |",
            "|---|---|---:|---|---|",
        ]
        for a, b in pairs:
            qids = sorted(by_config[a])
            if qids != sorted(by_config[b]):
                raise ValueError(f"{a}와 {b}의 질의가 다릅니다")
            for metric in METRICS:
                mean, low, high = paired_bootstrap(
                    [by_config[a][q][metric] for q in qids],
                    [by_config[b][q][metric] for q in qids],
                    n_boot,
                    seed,
                )
                lines.append(
                    f"| `{a}` - `{b}` | {metric} | {mean:+.3f} | [{low:+.3f}, {high:+.3f}] "
                    f"| {'예' if low <= 0 <= high else '아니오'} |"
                )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bootstrap.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
