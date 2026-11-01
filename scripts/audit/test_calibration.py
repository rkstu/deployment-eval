import sys, numpy as np; sys.path.insert(0, "src")
from utils.analysis import paired_test, holm
rng = np.random.default_rng(1)
def sim(n, epochs, base, drop, reps=600):
    hits = 0
    for _ in range(reps):
        p = np.clip(rng.beta(base * 4, (1 - base) * 4, n), 0, 1)       # item difficulty spread around `base`
        a = rng.binomial(epochs, p) / epochs
        b = rng.binomial(epochs, np.clip(p - drop, 0, 1)) / epochs
        hits += paired_test(a, b, n_perm=2000, seed=int(rng.integers(1e9)))["p"] < 0.05
    return hits / reps
print("Type I error (no true difference), should be <= 0.05:")
for n, base in [(39, 0.97), (39, 0.6), (55, 0.87), (83, 0.62)]:
    print(f"  n={n:3d} base={base}: 1 epoch {sim(n, 1, base, 0):.3f} | 3 epochs {sim(n, 3, base, 0):.3f}")
print("Power to detect a true 10-point drop, 3 epochs:")
for n, base in [(39, 0.97), (39, 0.6), (55, 0.87), (83, 0.62)]:
    print(f"  n={n:3d} base={base}: {sim(n, 3, base, 0.10, reps=300):.2f}   (1 epoch: {sim(n, 1, base, 0.10, reps=300):.2f})")
# Holm against a reference implementation
p = np.array([0.001, 0.04, 0.03, 0.2, 0.012]); ref = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.sort(p)))[np.argsort(np.argsort(p))]
print("Holm matches reference:", np.allclose(holm(p), ref))
