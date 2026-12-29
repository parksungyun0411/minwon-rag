# MRR·nDCG@10 차이의 부트스트랩 구간

`make bootstrap` 이 `results/per_query.jsonl` 에서 계산한다. 질의 단위 짝지은 복원추출 10,000회, seed 42, 95% 백분위수 구간.

측정 결과를 본 뒤에 더한 사후 분석이다. 비교마다 따로 낸 구간이고 다중 비교 보정은 하지 않았다. 질의 표본이 바뀔 때의 변동만 담으며 라벨 오차나 코퍼스 변화는 담지 않는다. 구간 끝이 0에 붙은 비교는 seed 를 바꾸면 0 포함 여부가 달라질 수 있다.

## 골든셋 `real` (질의 150건)

| 비교 (앞 - 뒤) | 지표 | 차이 | 95% 구간 | 0 포함 |
|---|---|---:|---|---|
| `bm25` - `dense-kure` | mrr | +0.012 | [-0.036, +0.061] | 예 |
| `bm25` - `dense-kure` | ndcg@10 | +0.003 | [-0.030, +0.039] | 예 |
| `dense-bge-m3` - `dense-kure` | mrr | -0.007 | [-0.037, +0.024] | 예 |
| `dense-bge-m3` - `dense-kure` | ndcg@10 | -0.010 | [-0.024, +0.005] | 예 |
| `hybrid-kure` - `dense-kure` | mrr | +0.045 | [+0.007, +0.085] | 아니오 |
| `hybrid-kure` - `dense-kure` | ndcg@10 | +0.040 | [+0.016, +0.066] | 아니오 |
| `hybrid-bge-m3` - `dense-kure` | mrr | +0.036 | [-0.004, +0.079] | 예 |
| `hybrid-bge-m3` - `dense-kure` | ndcg@10 | +0.033 | [+0.010, +0.059] | 아니오 |
| `hybrid-kure-rerank` - `dense-kure` | mrr | +0.027 | [-0.014, +0.070] | 예 |
| `hybrid-kure-rerank` - `dense-kure` | ndcg@10 | +0.033 | [+0.008, +0.059] | 아니오 |
| `hybrid-bge-m3-rerank` - `dense-kure` | mrr | +0.029 | [-0.013, +0.071] | 예 |
| `hybrid-bge-m3-rerank` - `dense-kure` | ndcg@10 | +0.034 | [+0.008, +0.062] | 아니오 |
| `hybrid-bge-m3` - `dense-bge-m3` | mrr | +0.044 | [-0.000, +0.087] | 예 |
| `hybrid-bge-m3` - `dense-bge-m3` | ndcg@10 | +0.043 | [+0.019, +0.068] | 아니오 |
| `hybrid-kure-rerank` - `hybrid-kure` | mrr | -0.018 | [-0.058, +0.023] | 예 |
| `hybrid-kure-rerank` - `hybrid-kure` | ndcg@10 | -0.007 | [-0.034, +0.020] | 예 |
| `hybrid-bge-m3-rerank` - `hybrid-bge-m3` | mrr | -0.008 | [-0.051, +0.036] | 예 |
| `hybrid-bge-m3-rerank` - `hybrid-bge-m3` | ndcg@10 | +0.001 | [-0.027, +0.028] | 예 |
