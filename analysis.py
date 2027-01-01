"""Build the sound map and compare nearest-neighbor matches with chance."""
import numpy as np
from umap import UMAP

K = 5

def analyze(rows, families):
    vectors = np.array([row['v'] for row in rows])
    # Only spelling-derived features enter UMAP. The colors are assigned separately.
    coords = UMAP(n_components=3, n_neighbors=15, min_dist=0.1,
                  metric='euclidean', random_state=42, n_jobs=1).fit_transform(vectors)
    for row, point in zip(rows, coords):
        row['umap'] = point.tolist()

    n = len(rows)
    all_ids = set(range(n))
    known = {i for i, row in enumerate(rows) if row['f'] >= 0}
    roots = {i for i in known if families[rows[i]['f']][0].startswith('√')}
    comparisons = {
        'theme': (all_ids, 'c'),
        'root': (roots, 'f'),
        'family': (known, 'f'),
    }
    results = {}
    for name, (queries, key) in comparisons.items():
        observed = expected = 0
        for i in sorted(queries):
            matches = {j for j in all_ids - {i} if rows[i][key] == rows[j][key]}
            expected += K * len(matches) / (n - 1)
            # Share the last slots evenly across equal-distance words. The displayed
            # list breaks ties by index, but the aggregate must be order-independent.
            distances = np.sum((vectors - vectors[i])**2, axis=1)
            distances[i] = np.inf
            cutoff = np.partition(distances, K-1)[K-1]
            tied = np.isclose(distances, cutoff, atol=1e-10, rtol=0)
            closer = (distances < cutoff) & ~tied
            weights = closer.astype(float) + tied * ((K - closer.sum()) / tied.sum())
            observed += weights[sorted(matches)].sum()
        total = K * len(queries)
        results[name] = dict(words=len(queries), pairs=total,
                             observed=round(100 * observed / total, 2),
                             random=round(100 * expected / total, 2))
    return results
