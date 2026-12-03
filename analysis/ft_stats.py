"""Paired test statistics for the fine-tuned seeds vs the baseline (appendix table).
Usage: python analysis/ft_stats.py RESULTS_DIR
Bootstrap: 10,000 paired resamples, seed 0 (same procedure as ppsafety/compare.py).
Paired t p-value from Student's t with n-1 df; exact two-sided McNemar."""
import sys, os, random
import pandas as pd
from scipy import stats
R = sys.argv[1]
b = pd.read_csv(os.path.join(R, 'baseline/test/predictions.csv')).set_index('pair_id')
for s in (1, 2, 3):
    f = pd.read_csv(os.path.join(R, f'finetune/ft_s{s}_test/predictions.csv')).set_index('pair_id').loc[b.index]
    ids = sorted(b.index)
    d = [int(f.correct[i]) - int(b.correct[i]) for i in ids]
    n = len(d)
    rng = random.Random(0)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    lo, hi = boots[250], boots[9749]
    t = stats.ttest_1samp(d, 0.0)
    nt, nb = d.count(1), d.count(-1)
    mc = stats.binomtest(nt, nt + nb, 0.5).pvalue
    print(f"seed {s}: diff {100*sum(d)/n:+.3f} CI [{100*lo:.3f}, {100*hi:.3f}] t_p {t.pvalue:.2e} mcnemar_p {mc:.2e} fixed {nt} broken {nb}")
