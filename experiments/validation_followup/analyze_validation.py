"""Patient-paired validation follow-up, retaining the original admission ranking policy."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))

import argparse
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_dl_models as old

DL = ["MLP", "TabM", "FTTransformer"]
FAIR = ["TabPFN_QC", *DL]
SEEDS = (42, 43, 97)
METRICS = ["AUROC", "AUPRC", "Brier", "Precision@20", "Recall@20"]
FILES = {"TabPFN_QC": "tabpfn", "TabPFN_raw": "tabpfn", "MLP": "mlp",
         "TabM": "tabm", "FTTransformer": "ft_transformer"}


def load_scores(run):
    frame = old.merge_clinical(old.merge_predictions())
    old.validate_comparison_data(frame)
    index = old.KEYS + [old.TARGET]
    saved = pd.read_csv(old.OUT / "dl_comparison_predictions.csv")
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), saved[frame.columns],
                                  check_exact=False, atol=1e-14, rtol=0)
    p = {(42, m): frame["prob_" + m].to_numpy() for m in old.MODEL_NAMES}
    for seed in SEEDS:
        for model, prefix in FILES.items():
            if (seed, model) in p:
                continue
            path = run / f"seed_{seed}" / model
            assert (path / "complete").is_file()
            data = pd.read_csv(path / (prefix + "_predictions.csv"))
            merged = frame[index].merge(data[index + ["risk_probability"]], on=index,
                                        validate="one_to_one", how="left")
            prob = merged.risk_probability
            assert len(data) == len(frame) and prob.between(0, 1).all()
            p[seed, model] = prob.to_numpy()
    counts = frame.prior_admission_count_365d
    assert counts.ge(0).all() and counts.mod(1).eq(0).all()
    frame["group"] = pd.cut(counts, [-1, 0, 2, 5, np.inf], labels=old.PRIOR_GROUPS)
    groups = frame.groupby("group", observed=True)[old.TARGET]
    assert list(groups.size()) == [464, 391, 224, 74] and list(groups.sum()) == [83, 94, 70, 41]
    return frame, p


def direct_metrics(y, prob):
    top = old.get_topk_indices(prob, 20)
    found = y[top].sum()
    return np.array([roc_auc_score(y, prob), average_precision_score(y, prob),
                     brier_score_loss(y, prob), found / len(top), found / y.sum()])


class WeightedRanking:
    """Scores for an admission sequence expanded by integer patient multiplicities."""
    def __init__(self, y, prob):
        self.order = np.argsort(-prob, kind="stable")
        self.labels = y[self.order]
        self.squared = (y - prob) ** 2
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(prob[self.order]))]

    def score(self, weight):
        w = weight[self.order]
        totals = np.cumsum(w)
        size = totals[-1]
        pos = w * self.labels
        npos = pos.sum()
        # Coalesce tied probabilities for AUROC and average precision.
        grouped = np.add.reduceat(w, self.starts)
        tp = np.add.reduceat(pos, self.starts)
        fp = grouped - tp
        seen = np.cumsum(grouped)
        cum_tp = np.cumsum(tp)
        precision = cum_tp / np.maximum(1, seen)
        auc = np.dot(fp, cum_tp - tp / 2) / (npos * (size - npos))
        ap = np.dot(tp, precision) / npos
        k = (size + 4) // 5
        stop = np.searchsorted(totals, k)
        caught = pos[:stop + 1].sum() - (totals[stop] - k) * self.labels[stop]
        return [auc, ap, weight @ self.squared / size, caught / k, caught / npos]


def bootstrap(frame, predictions, out, reps):
    rng = np.random.default_rng(20261126)
    y = frame[old.TARGET].to_numpy(dtype=int)
    _, patient = np.unique(frame.subject_id, return_inverse=True)
    clusters = patient.max() + 1
    keys = list(predictions)
    ranks = [WeightedRanking(y, predictions[key]) for key in keys]
    point = np.array([direct_metrics(y, predictions[key]) for key in keys])
    samples = np.empty((reps, len(keys), len(METRICS)))
    completed = 0
    while completed < reps:
        times = np.bincount(rng.integers(clusters, size=clusters), minlength=clusters)
        weight = times[patient]
        if weight @ y in (0, weight.sum()):
            continue
        samples[completed] = [rank.score(weight) for rank in ranks]
        if completed < 3:
            # Independent check against explicit cluster copies and the historical Top-K function.
            idx = np.repeat(np.arange(len(y)), weight)
            expected = [direct_metrics(y[idx], predictions[key][idx]) for key in keys]
            np.testing.assert_allclose(samples[completed], expected, rtol=1e-11, atol=1e-12)
        completed += 1

    rows = []
    for (seed, model), score in zip(keys, point):
        rows.append({"seed": seed, "model": model, **dict(zip(METRICS, score)),
                     "captured": round(score[-1] * y.sum())})
    metrics = pd.DataFrame(rows)
    for model, captured in zip(old.MODEL_NAMES, [98, 101, 99, 103]):
        assert int(metrics.loc[(metrics.model == model) & (metrics.seed == 42), "captured"].iloc[0]) == captured
    saved = pd.read_csv(old.OUT / "dl_comparison_metrics.csv").set_index("model")
    for model in old.MODEL_NAMES:
        expected = saved.loc[model, ["AUROC", "AUPRC", "Brier_Score", "Precision@20", "Recall@20"]]
        np.testing.assert_allclose(point[keys.index((42, model))], expected.to_numpy(dtype=float), atol=1e-12)
    metrics.to_csv(out / "seed_metrics.csv", index=False)
    metrics[metrics.model != "TabPFN"].groupby("model")[METRICS + ["captured"]].agg(
        ["mean", "std", "min", "max"]).to_csv(out / "seed_stability.csv")

    historical = list(combinations(old.MODEL_NAMES, 2))
    fair = list(combinations(FAIR, 2))
    checks = [("TabPFN_raw", "TabPFN_QC"), ("TabPFN", "TabPFN_raw"), ("TabPFN", "TabPFN_QC")]
    families = [("historical_42", [42], historical), ("common_QC_42", [42], fair),
                ("QC_controls_42", [42], checks), ("common_QC_mean", SEEDS, fair),
                ("raw_vs_QC_mean", SEEDS, checks[:1])]
    rows = []
    for family, seeds, pairs in families:
        deltas, draws = [], []
        for reference, candidate in pairs:
            a = [keys.index((seed, reference)) for seed in seeds]
            b = [keys.index((seed, candidate)) for seed in seeds]
            deltas.append((point[b] - point[a]).mean(axis=0))
            draws.append((samples[:, b] - samples[:, a]).mean(axis=1))
        delta, draw = np.asarray(deltas), np.stack(draws, axis=1)
        lo, hi = np.quantile(draw, [.025, .975], axis=0)
        # Exploratory simultaneous sensitivity within a family of pairs x five metrics.
        sd = draw.std(axis=0, ddof=1)
        z = np.divide(draw - delta, sd, out=np.zeros_like(draw), where=sd > 1e-12)
        critical = np.quantile(np.abs(z).max(axis=(1, 2)), .95)
        for i, (reference, candidate) in enumerate(pairs):
            for j, metric in enumerate(METRICS):
                d, half = delta[i, j], critical * sd[i, j]
                rows.append(dict(family=family, reference=reference, candidate=candidate,
                                 metric=metric, delta=d, lower95=lo[i, j], upper95=hi[i, j],
                                 simultaneous_lower95=d-half, simultaneous_upper95=d+half,
                                 patients=clusters, replicates=reps))
    pd.DataFrame(rows).to_csv(out / "paired_differences.csv", index=False)


def overlap(frame, scores, out):
    y = frame[old.TARGET].to_numpy(bool)
    pairs, patterns, group_rows = [], [], []
    for panel, models in [("historical", old.MODEL_NAMES), ("common_QC", FAIR)]:
        flags = {}
        for model in models:
            picked = np.zeros(len(y), dtype=bool)
            picked[old.get_topk_indices(scores[42, model], 20)] = True
            flags[model] = picked
        cases = frame[old.KEYS + [old.TARGET, "group"]].assign(**flags)
        cases.to_csv(out / f"case_flags_{panel}.csv", index=False)
        for group in ["all", *old.PRIOR_GROUPS]:
            mask = np.ones(len(y), dtype=bool) if group == "all" else frame.group.eq(group).to_numpy()
            pat = cases.loc[mask].groupby(models)[old.TARGET].agg(["size", "sum"]).reset_index()
            patterns.append(pat.rename(columns={"size":"admissions", "sum":"events"}).assign(panel=panel, group=group))
            for m, flag in flags.items():
                group_rows.append(dict(panel=panel, group=group, model=m, admissions=mask.sum(),
                                       events=(mask & y).sum(), selected=(mask & flag).sum(),
                                       captured=(mask & y & flag).sum(), missed=(mask & y & ~flag).sum()))
            for a, b in combinations(models, 2):
                fa, fb = flags[a], flags[b]
                both = mask & fa & fb
                either = mask & (fa | fb)
                pairs.append(dict(panel=panel, group=group, model_a=a, model_b=b,
                                  both=both.sum(), either=either.sum(),
                                  jaccard=both.sum()/either.sum() if either.any() else np.nan,
                                  captured_both=(y & both).sum(), captured_only_a=(mask & y & fa & ~fb).sum(),
                                  captured_only_b=(mask & y & fb & ~fa).sum(),
                                  missed_by_both=(mask & y & ~either).sum()))
    pd.concat(patterns).to_csv(out / "selection_patterns.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "selection_pairs.csv", index=False)
    pd.DataFrame(group_rows).to_csv(out / "capture_by_365d.csv", index=False)


def calibration(frame, scores, out):
    y = frame[old.TARGET].to_numpy()
    rows, bins = [], []
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, .65], [0, .65], "--", color="gray", label="Ideal")
    for model in [*old.MODEL_NAMES, "TabPFN_QC"]:
        p = scores[42, model]
        # Same five quantile bins and boundary convention as sklearn.calibration_curve.
        edges = np.percentile(p, [20, 40, 60, 80])
        table = pd.DataFrame({"y": y, "p": p, "bin": np.searchsorted(edges, p) + 1})
        table = table.groupby("bin").agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
        obs, pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
        np.testing.assert_allclose(table.observed, obs)
        np.testing.assert_allclose(table.predicted, pred)
        bins.append(table.reset_index().assign(model=model))
        z = logit(np.clip(p, 1e-12, 1 - 1e-12))
        offset = brentq(lambda a: expit(z+a).mean() - y.mean(), -40, 40)
        design = np.column_stack([np.ones(len(z)), z])
        def likelihood(beta):
            eta = design @ beta
            return np.logaddexp(0, eta).sum() - y @ eta, design.T @ (expit(eta) - y)
        fit = minimize(likelihood, [0., 1.], jac=True, method="BFGS")
        assert fit.success or np.linalg.norm(fit.jac) < 1e-4
        rows.append(dict(model=model, observed=y.mean(), predicted=p.mean(), bias=p.mean()-y.mean(),
                         brier=brier_score_loss(y, p), ece5=np.average(abs(obs-pred), weights=table.n),
                         calibration_in_large=offset, calibration_intercept=fit.x[0], slope=fit.x[1]))
        ax.plot(pred, obs, marker="o", label=model)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed readmission rate",
           title="30-day readmission calibration on validation", aspect="equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    pd.concat(bins).to_csv(out / "calibration_bins.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--replicates", type=int, default=5000)
    args = parser.parse_args()
    if args.replicates < 2000:
        raise ValueError("At least 2,000 valid paired draws required")
    frame, scores = load_scores(args.run)
    out = args.run / "analysis"
    out.mkdir(exist_ok=False)
    overlap(frame, scores, out)
    calibration(frame, scores, out)
    bootstrap(frame, scores, out, args.replicates)
    (out / "complete").touch(exist_ok=False)


if __name__ == "__main__":
    main()
