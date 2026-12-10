from collections import defaultdict

def rrf_fuse(rankings: list, k: int = 60) -> list:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)