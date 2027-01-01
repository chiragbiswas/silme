"""Project the actual held-out embeddings for visualization, after scoring."""
import numpy as np
from sklearn.decomposition import PCA

def rounded(points):
    return np.round(points, 5).tolist()

def focus(source, prediction, truth, neighbors):
    # Keep the entire prediction/answer triangle in the first two axes.
    # The third axis is the largest remaining direction among the candidates.
    vectors = np.vstack([prediction, truth, neighbors]) - source
    basis = []
    for vector in vectors:
        remainder = vector.copy()
        for axis in basis:
            remainder -= (remainder @ axis) * axis
        length = np.linalg.norm(remainder)
        if length > 1e-9:
            basis.append(remainder / length)
        if len(basis) == 3:
            break
    projection = vectors @ np.array(basis).T
    if len(basis) < 3:
        projection = np.pad(projection, ((0, 0), (0, 3 - len(basis))))
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        original = np.vstack([np.zeros_like(source), vectors[:2]])
        plotted = np.vstack([np.zeros(3), projection[:2]])
        assert np.isclose(np.linalg.norm(original[a]-original[b]), np.linalg.norm(plotted[a]-plotted[b]))
    return rounded(projection)

def project(q, predictions, s, targets, known, queries, ranked):
    # A single common projection for the overview. The supervised estimator
    # has already been fitted and evaluated independently in each fold.
    data = np.vstack([q, predictions, s])
    pca = PCA(n_components=3, svd_solver='randomized', random_state=42)
    xyz = pca.fit_transform(data)
    n = len(q)
    ids = {t:i for i,t in enumerate(targets)}
    local = []
    for i, query in enumerate(queries):
        best = next(j for j in ranked[i] if targets[j] in known[query])
        local.append(dict(answer=targets[best], points=focus(q[i], predictions[i], s[best], s[ranked[i,:5]])))
    return dict(source=rounded(xyz[:n]), predicted=rounded(xyz[n:2*n]), target=rounded(xyz[2*n:]),
                variance=round(100*pca.explained_variance_ratio_.sum(), 1), local=local)
