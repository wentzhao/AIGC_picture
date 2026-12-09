import csv
import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score


def select_threshold(rows, scores, limit):
    if len(rows) != len(scores) or not all(math.isfinite(score) and 0 <= score <= 1 for score in scores):
        raise ValueError("Threshold selection requires one finite score between 0 and 1 per development image")
    real_scores = {}
    fake_scores = []
    for row, score in zip(rows, scores):
        if row["label"] == 1:
            fake_scores.append(score)
        else:
            group = row["group_id"]
            real_scores[group] = max(real_scores.get(group, 0), score)
    if not real_scores or not fake_scores:
        raise ValueError("Threshold selection requires real and generated development images")
    real = np.sort(list(real_scores.values()))
    fake = np.sort(fake_scores)
    thresholds = np.array(sorted({*scores, math.nextafter(max(scores), math.inf)}))
    false_positive = len(real) - np.searchsorted(real, thresholds)
    true_positive = len(fake) - np.searchsorted(fake, thresholds)
    eligible = np.flatnonzero(false_positive / len(real) <= limit)
    best = max(eligible, key=lambda i: (true_positive[i], -false_positive[i], thresholds[i]))
    return float(thresholds[best])


def prediction_row(row, method, score, threshold, prediction, seconds, error=""):
    return {
        **row,
        "method": method,
        "score": score,
        "threshold": threshold,
        "prediction": prediction,
        "status": "error" if error else "ok",
        "seconds": seconds,
        "error": error,
    }


def classification_metrics(rows):
    result = {"samples": len(rows)}
    valid = [row for row in rows if row["status"] == "ok"]
    real = [row for row in valid if row["label"] == 0]
    fake = [row for row in valid if row["label"] == 1]
    tp = sum(row["prediction"] == 1 for row in fake)
    tn = sum(row["prediction"] == 0 for row in real)
    result.update({
        "real": sum(row["label"] == 0 for row in rows),
        "generated": sum(row["label"] == 1 for row in rows),
        "valid_real": len(real),
        "valid_generated": len(fake),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "coverage": len(valid) / len(rows) if rows else None,
        "accuracy": (tp + tn) / len(valid) if valid else None,
        "accuracy_all": (tp + tn) / len(rows) if rows else None,
        "balanced_accuracy": (tn / len(real) + tp / len(fake)) / 2 if real and fake else None,
        "recall": tp / len(fake) if fake else None,
        "false_positive_rate": (len(real) - tn) / len(real) if real else None,
        "confusion_matrix": {"tn": tn, "fp": len(real) - tn, "fn": len(fake) - tp, "tp": tp},
        "ap": None,
    })
    if real and fake and all(row["score"] is not None for row in valid):
        result["ap"] = float(average_precision_score(
            [row["label"] for row in valid], [row["score"] for row in valid],
        ))
    return result


def summarize(rows):
    by_domain = defaultdict(list)
    unique_real = {}
    for row in rows:
        by_domain[row["domain"]].append(row)
        if row["label"] == 0 and row["status"] == "ok":
            group = row["group_id"]
            unique_real[group] = max(unique_real.get(group, 0), row["prediction"])
    domains = {name: classification_metrics(rows) for name, rows in sorted(by_domain.items())}
    aps = [metrics["ap"] for metrics in domains.values() if metrics["ap"] is not None]
    return {
        "domains": domains,
        "overall": classification_metrics(rows),
        "macro_ap": float(np.mean(aps)) if aps and len(aps) == len(domains) else None,
        "unique_real_groups_with_predictions": len(unique_real),
        "unique_real_group_fpr": sum(unique_real.values()) / len(unique_real) if unique_real else None,
    }


def read_predictions(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"sample_id", "domain", "group_id", "label", "method", "status", "prediction", "score"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing prediction columns in {path}: {sorted(required - set(reader.fieldnames or []))}")
        for number, row in enumerate(reader, start=2):
            try:
                sample_id = row["sample_id"]
                if not all(row[field] for field in required - {"prediction", "score"}) or sample_id in rows:
                    raise ValueError("Missing identifying data or duplicate sample_id")
                row["label"] = int(row["label"])
                if row["label"] not in (0, 1):
                    raise ValueError("Invalid true label")
                if row["status"] == "ok":
                    row["prediction"] = int(row["prediction"])
                    if row["prediction"] not in (0, 1):
                        raise ValueError("Invalid predicted label")
                    row["score"] = float(row["score"]) if row["score"] else None
                    if row["score"] is not None and not math.isfinite(row["score"]):
                        raise ValueError("Non-finite prediction score")
                else:
                    row["prediction"] = row["score"] = None
                rows[sample_id] = row
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not rows or len({row["method"] for row in rows.values()}) != 1:
        raise ValueError(f"Expected predictions for one method in {path}")
    return rows


def full_cohort_metrics(summary):
    overall = summary["overall"]
    return {"accuracy_all": overall["accuracy_all"], "coverage": overall["coverage"]}


def valid_metrics(summary, domains):
    overall = summary["overall"]
    metrics = {
        "macro_ap": summary["macro_ap"] if summary["domains"].keys() == domains else None,
        "unique_real_group_fpr": summary["unique_real_group_fpr"],
        "recall": overall["recall"], "accuracy": overall["accuracy"],
        "false_positive_rate": overall["false_positive_rate"],
        "balanced_accuracy": overall["balanced_accuracy"],
    }
    metrics.update({f"ap/{domain}": values["ap"] for domain, values in summary["domains"].items()})
    return metrics


def metric_differences(left, right):
    return {name: value - right[name] for name, value in left.items() if value is not None and right.get(name) is not None}


def diagnostic_changes(reference, predictions):
    if reference.keys() != {row["sample_id"] for row in predictions}:
        raise ValueError("Original and diagnostic predictions must cover the same sample IDs")
    by_domain = defaultdict(list)
    pairs = []
    for after in predictions:
        before = reference[after["sample_id"]]
        if any(before.get(key) != after[key] for key in ("label", "domain", "group_id", "method", "path")):
            raise ValueError(f"Original and diagnostic prediction metadata differ for {after['sample_id']}")
        try:
            same_threshold = float(before["threshold"]) == after["threshold"]
        except (KeyError, TypeError, ValueError):
            same_threshold = False
        if not same_threshold:
            raise ValueError(f"Original and diagnostic thresholds differ for {after['sample_id']}")
        if before["status"] == after["status"] == "ok":
            pair = (before, after)
            pairs.append(pair)
            by_domain[after["domain"]].append(pair)

    def changes(valid):
        before = classification_metrics([left for left, _ in valid])
        after = classification_metrics([right for _, right in valid])
        flips = sum(left["prediction"] != right["prediction"] for left, right in valid)
        metrics = ("ap", "false_positive_rate", "recall", "balanced_accuracy")
        return {
            "common_valid_samples": len(valid), "flips": flips, "flip_rate": flips / len(valid) if valid else None,
            "metrics_after_minus_before": metric_differences({key: after[key] for key in metrics}, before),
        }

    domains = sorted({row["domain"] for row in predictions})
    return {"overall": changes(pairs), "domains": {domain: changes(by_domain[domain]) for domain in domains}}


def common_valid_summaries(left, right, left_summary, right_summary):
    if left_summary["overall"]["coverage"] == right_summary["overall"]["coverage"] == 1:
        return len(left), left_summary, right_summary
    paired = [(a, b) for a, b in zip(left, right) if a["status"] == b["status"] == "ok"]
    return len(paired), summarize([a for a, _ in paired]), summarize([b for _, b in paired])


def resample_groups(groups, rng):
    sampled = rng.integers(len(groups), size=len(groups))
    return [(copy, sample_id) for copy, index in enumerate(sampled) for sample_id in groups[index]]


def confidence_intervals(replicates, estimates):
    intervals = {}
    for name, estimate in estimates.items():
        if estimate is None:
            continue
        samples = [replicate[name] for replicate in replicates if replicate.get(name) is not None]
        if samples:
            intervals[name] = {"estimate": estimate, "ci95": np.percentile(samples, [2.5, 97.5]).tolist(),
                               "replicates_used": len(samples)}
    return intervals


def compare_predictions(paths, replicates, seed):
    models = [read_predictions(path) for path in paths]
    reference = models[0]
    for path, rows in zip(paths[1:], models[1:]):
        if rows.keys() != reference.keys():
            raise ValueError(f"Prediction sample IDs differ between {paths[0]} and {path}")
        for sample_id, source_row in reference.items():
            if any(rows[sample_id][key] != source_row[key] for key in ("label", "domain", "group_id")):
                raise ValueError(f"Label, domain or group mismatch for {sample_id} in {path}")

    pairs = list(combinations(range(len(models)), 2))
    results = [[rows[sample_id] for sample_id in reference] for rows in models]
    domains = {row["domain"] for row in reference.values()}
    observed = [summarize(rows) for rows in results]
    method_replicates = [[] for _ in models]
    full_cohort_replicates = [[] for _ in pairs]
    common_valid_replicates = [[] for _ in pairs]
    grouped_ids = defaultdict(list)
    for sample_id, row in reference.items():
        grouped_ids[row["group_id"]].append(sample_id)
    groups = list(grouped_ids.values())
    rng = np.random.default_rng(seed)
    for _ in range(replicates):
        sample = resample_groups(groups, rng)
        sampled_rows = [[{**rows[sample_id], "group_id": copy} for copy, sample_id in sample] for rows in models]
        summaries = [summarize(rows) for rows in sampled_rows]
        for target, summary in zip(method_replicates, summaries):
            target.append({**full_cohort_metrics(summary), **valid_metrics(summary, domains)})
        for index, (left, right) in enumerate(pairs):
            left_summary, right_summary = summaries[left], summaries[right]
            full_cohort_replicates[index].append(metric_differences(
                full_cohort_metrics(left_summary), full_cohort_metrics(right_summary),
            ))
            _, left_common, right_common = common_valid_summaries(
                sampled_rows[left], sampled_rows[right], left_summary, right_summary,
            )
            common_valid_replicates[index].append(metric_differences(
                valid_metrics(left_common, domains), valid_metrics(right_common, domains),
            ))

    comparisons = []
    for index, (left, right) in enumerate(pairs):
        left_summary, right_summary = observed[left], observed[right]
        common_count, left_common, right_common = common_valid_summaries(
            results[left], results[right], left_summary, right_summary,
        )
        full_differences = metric_differences(full_cohort_metrics(left_summary), full_cohort_metrics(right_summary))
        common_differences = metric_differences(valid_metrics(left_common, domains), valid_metrics(right_common, domains))
        comparisons.append({
            "left": left, "right": right,
            "full_cohort_difference_left_minus_right": full_differences,
            "full_cohort_difference_ci95": confidence_intervals(full_cohort_replicates[index], full_differences),
            "common_valid_samples": common_count,
            "common_valid_left": left_common,
            "common_valid_right": right_common,
            "common_valid_difference_left_minus_right": common_differences,
            "common_valid_difference_ci95": confidence_intervals(common_valid_replicates[index], common_differences),
        })

    return {
        "bootstrap_seed": seed, "bootstrap_replicates": replicates,
        "sample_groups": len(groups),
        "methods": [
            {
                "path": str(path.resolve()), "method": results[index][0]["method"], "results": summary,
                "intervals": confidence_intervals(method_replicates[index], {
                    **full_cohort_metrics(summary), **valid_metrics(summary, domains),
                }),
            }
            for index, (path, summary) in enumerate(zip(paths, observed))
        ],
        "paired_comparisons": comparisons,
    }
