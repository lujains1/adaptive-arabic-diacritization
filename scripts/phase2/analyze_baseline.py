"""Phase 2 analysis from the original notebook; repository-relative I/O.
Recompute the three baseline comparisons from the original Harness sample logs.
"""
from pathlib import Path

# Locate the extracted repository from its root or the notebook directory.
ROOT = Path(__file__).resolve().parents[2]
BASELINE_ROOT = ROOT / "outputs" / "baseline"
print("BASELINE_ROOT =", BASELINE_ROOT.relative_to(ROOT))

import json
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 120)


def extract_choice_scores(filtered_resps):
    scores = []

    for item in filtered_resps:
        value = item

        if isinstance(item, (list, tuple)):
            if len(item) == 0:
                continue
            value = item[0]

        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                continue
            value = value[0]

        scores.append(float(value))

    return scores


def top2_margin(filtered_resps):
    scores = np.asarray(
        extract_choice_scores(filtered_resps),
        dtype=float
    )

    if len(scores) < 2:
        return np.nan

    shifted = scores - scores.max()
    probs = np.exp(shifted)
    probs = probs / probs.sum()

    top2 = np.sort(probs)[-2:]

    return float(top2[-1] - top2[-2])


def load_samples(condition, baseline_root=BASELINE_ROOT):
    condition_dir = baseline_root / condition
    files_found = sorted(condition_dir.rglob("samples_*.jsonl"))

    if not files_found:
        raise FileNotFoundError(
            f"No samples_*.jsonl found under {condition_dir}"
        )

    rows = []

    for fp in files_found:
        with open(fp, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                sample = json.loads(line)
                doc = sample.get("doc", {})

                qid = (
                    doc.get("ID")
                    if "ID" in doc
                    else doc.get("id", sample.get("doc_id"))
                )

                acc = sample.get("acc")
                if acc is None:
                    acc = sample.get("metrics", {}).get("acc")

                rows.append({
                    "ID": qid,
                    "question": doc.get("Question", doc.get("question")),
                    "subject": doc.get("Subject", doc.get("subject")),
                    "group": doc.get("Group", doc.get("group")),
                    "target": sample.get("target"),
                    "acc": int(float(acc)),
                    "filtered_resps": sample.get("filtered_resps"),
                    "source_file": str(fp),
                    "source_line": line_number,
                })

    df = pd.DataFrame(rows)

    if df["ID"].isna().any():
        raise ValueError(
            f"{condition}: some rows have no usable ID."
        )

    if df["ID"].duplicated().any():
        dupes = (
            df.loc[df["ID"].duplicated(keep=False), "ID"]
            .head(20)
            .tolist()
        )
        raise ValueError(
            f"{condition}: duplicate IDs found. Examples: {dupes}"
        )

    return df

undiac = load_samples("undiac")
wild   = load_samples("wild")
full   = load_samples("full")

print("Undiac:", len(undiac), "rows |", undiac["ID"].nunique(), "unique IDs")
print("Wild:  ", len(wild),   "rows |", wild["ID"].nunique(),   "unique IDs")
print("Full:  ", len(full),   "rows |", full["ID"].nunique(),   "unique IDs")

ids_u = set(undiac["ID"])
ids_w = set(wild["ID"])
ids_f = set(full["ID"])

print("Undiac ∩ Wild:", len(ids_u & ids_w))
print("Undiac ∩ Full:", len(ids_u & ids_f))
print("All three:    ", len(ids_u & ids_w & ids_f))

if not (ids_u == ids_w == ids_f):
    raise ValueError(
        "Question IDs are not perfectly aligned."
    )

print("✓ IDs are perfectly aligned.")

published = {
    "Undiac": 62.5,
    "Wild": 62.4,
    "Full": 56.6,
}

overall = pd.DataFrame([
    {
        "Condition": "Undiac",
        "N": len(undiac),
        "Correct": int(undiac["acc"].sum()),
        "Errors": int((1 - undiac["acc"]).sum()),
        "Reproduced Accuracy (%)": undiac["acc"].mean() * 100,
        "Published Accuracy (%)": published["Undiac"],
    },
    {
        "Condition": "Wild",
        "N": len(wild),
        "Correct": int(wild["acc"].sum()),
        "Errors": int((1 - wild["acc"]).sum()),
        "Reproduced Accuracy (%)": wild["acc"].mean() * 100,
        "Published Accuracy (%)": published["Wild"],
    },
    {
        "Condition": "Full",
        "N": len(full),
        "Correct": int(full["acc"].sum()),
        "Errors": int((1 - full["acc"]).sum()),
        "Reproduced Accuracy (%)": full["acc"].mean() * 100,
        "Published Accuracy (%)": published["Full"],
    },
])

overall["Difference (pp)"] = (
    overall["Reproduced Accuracy (%)"]
    - overall["Published Accuracy (%)"]
)

print(overall.round(4))

missing_resps = undiac["filtered_resps"].isna().sum()
print("Rows with missing filtered_resps:", missing_resps)

if missing_resps:
    raise ValueError(
        "Some Undiac rows are missing filtered_resps."
    )

undiac = undiac.copy()
undiac["margin"] = undiac["filtered_resps"].apply(top2_margin)

print("Missing margins:", undiac["margin"].isna().sum())
print(undiac["margin"].describe())

labels = [
    "Q1 — Lowest",
    "Q2",
    "Q3",
    "Q4 — Highest",
]

try:
    undiac["confidence_quartile"] = pd.qcut(
        undiac["margin"],
        q=4,
        labels=labels,
    )
    quartile_method = "Direct qcut"
except ValueError:
    undiac["confidence_quartile"] = pd.qcut(
        undiac["margin"].rank(method="first"),
        q=4,
        labels=labels,
    )
    quartile_method = "Rank-based qcut fallback"

print("Quartile method:", quartile_method)

table1_confidence = (
    undiac
    .groupby("confidence_quartile", observed=True)
    .agg(
        N=("ID", "size"),
        Correct=("acc", "sum"),
        Mean_Margin=("margin", "mean"),
        Accuracy=("acc", "mean"),
    )
    .reset_index()
)

table1_confidence["Errors"] = (
    table1_confidence["N"]
    - table1_confidence["Correct"]
)

table1_confidence["Accuracy (%)"] = (
    table1_confidence["Accuracy"] * 100
)

table1_confidence["Error Rate (%)"] = (
    100 - table1_confidence["Accuracy (%)"]
)

table1_confidence = table1_confidence[
    [
        "confidence_quartile",
        "N",
        "Correct",
        "Errors",
        "Mean_Margin",
        "Accuracy (%)",
        "Error Rate (%)",
    ]
]

print(table1_confidence.round(4))

def paired_transition_table(base_df, other_df, other_name):
    other_col = f"acc_{other_name.lower()}"

    paired = (
        base_df[["ID", "acc"]]
        .rename(columns={"acc": "acc_undiac"})
        .merge(
            other_df[["ID", "acc"]].rename(
                columns={"acc": other_col}
            ),
            on="ID",
            how="inner",
            validate="one_to_one",
        )
    )

    transitions = {
        "Correct → Correct": int(
            (
                (paired["acc_undiac"] == 1)
                & (paired[other_col] == 1)
            ).sum()
        ),
        "Wrong → Wrong": int(
            (
                (paired["acc_undiac"] == 0)
                & (paired[other_col] == 0)
            ).sum()
        ),
        "Wrong → Correct (Benefit)": int(
            (
                (paired["acc_undiac"] == 0)
                & (paired[other_col] == 1)
            ).sum()
        ),
        "Correct → Wrong (Harm)": int(
            (
                (paired["acc_undiac"] == 1)
                & (paired[other_col] == 0)
            ).sum()
        ),
    }

    out = pd.DataFrame({
        "Transition": list(transitions.keys()),
        f"Undiac → {other_name} Count": list(transitions.values()),
    })

    out[f"Undiac → {other_name} Share (%)"] = (
        out[f"Undiac → {other_name} Count"]
        / len(paired)
        * 100
    )

    return paired, out


paired_wild, trans_wild = paired_transition_table(
    undiac, wild, "Wild"
)

paired_full, trans_full = paired_transition_table(
    undiac, full, "Full"
)

table2_transitions = trans_wild.merge(
    trans_full,
    on="Transition",
)

print(table2_transitions.round(4))

def benefit_harm_summary(paired, other_name):
    other_col = f"acc_{other_name.lower()}"

    benefit = int(
        (
            (paired["acc_undiac"] == 0)
            & (paired[other_col] == 1)
        ).sum()
    )

    harm = int(
        (
            (paired["acc_undiac"] == 1)
            & (paired[other_col] == 0)
        ).sum()
    )

    return {
        "Comparison": f"Undiac → {other_name}",
        "Benefit (Wrong→Correct)": benefit,
        "Harm (Correct→Wrong)": harm,
        "Net Correct Change": benefit - harm,
    }


benefit_harm = pd.DataFrame([
    benefit_harm_summary(paired_wild, "Wild"),
    benefit_harm_summary(paired_full, "Full"),
])

print(benefit_harm)

confidence_info = (
    undiac[
        [
            "ID",
            "margin",
            "confidence_quartile",
            "acc",
        ]
    ]
    .rename(columns={"acc": "acc_undiac"})
)


def benefit_by_confidence(
    confidence_df,
    other_df,
    other_name,
):
    other_col = f"acc_{other_name.lower()}"

    merged = confidence_df.merge(
        other_df[["ID", "acc"]].rename(
            columns={"acc": other_col}
        ),
        on="ID",
        how="inner",
        validate="one_to_one",
    )

    beneficial = merged[
        (merged["acc_undiac"] == 0)
        & (merged[other_col] == 1)
    ].copy()

    quartile_sizes = (
        merged
        .groupby(
            "confidence_quartile",
            observed=True
        )["ID"]
        .size()
        .rename("Quartile N")
    )

    benefit_counts = (
        beneficial
        .groupby(
            "confidence_quartile",
            observed=True
        )["ID"]
        .size()
        .reindex(
            quartile_sizes.index,
            fill_value=0,
        )
        .rename("Beneficial Cases")
    )

    out = pd.concat(
        [quartile_sizes, benefit_counts],
        axis=1
    ).reset_index()

    total_beneficial = int(
        out["Beneficial Cases"].sum()
    )

    if total_beneficial > 0:
        out["Share of All Beneficial Cases (%)"] = (
            out["Beneficial Cases"]
            / total_beneficial
            * 100
        )
    else:
        out["Share of All Beneficial Cases (%)"] = 0.0

    out["Beneficial Rate Within Quartile (%)"] = (
        out["Beneficial Cases"]
        / out["Quartile N"]
        * 100
    )

    out["Condition"] = other_name

    return merged, beneficial, out, total_beneficial


merged_wild, beneficial_wild, benefit_conf_wild, n_benefit_wild = benefit_by_confidence(
    confidence_info,
    wild,
    "Wild",
)

merged_full, beneficial_full, benefit_conf_full, n_benefit_full = benefit_by_confidence(
    confidence_info,
    full,
    "Full",
)

print("Wild beneficial cases:", n_benefit_wild)
print("Full beneficial cases:", n_benefit_full)

wild_view = (
    benefit_conf_wild[
        [
            "confidence_quartile",
            "Beneficial Cases",
            "Share of All Beneficial Cases (%)",
            "Beneficial Rate Within Quartile (%)",
        ]
    ]
    .rename(columns={
        "Beneficial Cases":
            "Wild Beneficial Cases",
        "Share of All Beneficial Cases (%)":
            "Wild Share of Benefits (%)",
        "Beneficial Rate Within Quartile (%)":
            "Wild Benefit Rate in Quartile (%)",
    })
)

full_view = (
    benefit_conf_full[
        [
            "confidence_quartile",
            "Beneficial Cases",
            "Share of All Beneficial Cases (%)",
            "Beneficial Rate Within Quartile (%)",
        ]
    ]
    .rename(columns={
        "Beneficial Cases":
            "Full Beneficial Cases",
        "Share of All Beneficial Cases (%)":
            "Full Share of Benefits (%)",
        "Beneficial Rate Within Quartile (%)":
            "Full Benefit Rate in Quartile (%)",
    })
)

table3_benefit_confidence = wild_view.merge(
    full_view,
    on="confidence_quartile",
)

print(table3_benefit_confidence.round(4))

lower_labels = [
    "Q1 — Lowest",
    "Q2",
]

wild_lower = benefit_conf_wild.loc[
    benefit_conf_wild[
        "confidence_quartile"
    ].isin(lower_labels),
    "Beneficial Cases",
].sum()

full_lower = benefit_conf_full.loc[
    benefit_conf_full[
        "confidence_quartile"
    ].isin(lower_labels),
    "Beneficial Cases",
].sum()

wild_lower_pct = (
    wild_lower / n_benefit_wild * 100
    if n_benefit_wild
    else np.nan
)

full_lower_pct = (
    full_lower / n_benefit_full * 100
    if n_benefit_full
    else np.nan
)

lower_half_summary = pd.DataFrame([
    {
        "Condition": "Wild",
        "Total Beneficial Cases": n_benefit_wild,
        "Beneficial Cases in Q1+Q2": int(wild_lower),
        "Share in Lower Half (%)": wild_lower_pct,
    },
    {
        "Condition": "Full",
        "Total Beneficial Cases": n_benefit_full,
        "Beneficial Cases in Q1+Q2": int(full_lower),
        "Share in Lower Half (%)": full_lower_pct,
    },
])

print(lower_half_summary.round(4))

full_examples = (
    undiac[
        [
            "ID",
            "question",
            "subject",
            "group",
            "acc",
            "margin",
            "confidence_quartile",
        ]
    ]
    .rename(columns={"acc": "acc_undiac"})
    .merge(
        full[["ID", "acc"]].rename(
            columns={"acc": "acc_full"}
        ),
        on="ID",
        validate="one_to_one",
    )
)

beneficial_examples = full_examples[
    (full_examples["acc_undiac"] == 0)
    & (full_examples["acc_full"] == 1)
].sort_values("margin")

harmful_examples = full_examples[
    (full_examples["acc_undiac"] == 1)
    & (full_examples["acc_full"] == 0)
].sort_values("margin")

print("Lowest-confidence Full-benefit examples:")
print(
    beneficial_examples[
        [
            "ID",
            "subject",
            "confidence_quartile",
            "margin",
            "question",
        ]
    ].head(10)
)

print("\nLowest-confidence Full-harm examples:")
print(
    harmful_examples[
        [
            "ID",
            "subject",
            "confidence_quartile",
            "margin",
            "question",
        ]
    ].head(10)
)

assert len(undiac) == len(wild) == len(full)

assert undiac["ID"].nunique() == len(undiac)
assert wild["ID"].nunique() == len(wild)
assert full["ID"].nunique() == len(full)

assert table1_confidence["N"].sum() == len(undiac)

assert (
    table2_transitions["Undiac → Wild Count"].sum()
    == len(undiac)
)

assert (
    table2_transitions["Undiac → Full Count"].sum()
    == len(undiac)
)

assert (
    benefit_conf_wild["Beneficial Cases"].sum()
    == n_benefit_wild
)

assert (
    benefit_conf_full["Beneficial Cases"].sum()
    == n_benefit_full
)

print("✓ All consistency checks passed.")

from pathlib import Path

OUT = ROOT / "work" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)

overall.to_csv(
    OUT / "overall_reproduction_summary.csv",
    index=False,
)

table1_confidence.to_csv(
    OUT / "table1_model_confidence.csv",
    index=False,
)

table2_transitions.to_csv(
    OUT / "table2_instance_level_transitions.csv",
    index=False,
)

benefit_harm.to_csv(
    OUT / "table2_benefit_harm_summary.csv",
    index=False,
)

table3_benefit_confidence.to_csv(
    OUT / "table3_confidence_vs_benefit.csv",
    index=False,
)

lower_half_summary.to_csv(
    OUT / "table3_lower_half_summary.csv",
    index=False,
)

beneficial_examples.to_csv(
    OUT / "full_beneficial_examples.csv",
    index=False,
)

harmful_examples.to_csv(
    OUT / "full_harmful_examples.csv",
    index=False,
)

print("Saved:")
for p in sorted(OUT.iterdir()):
    print("-", p.name)

# Cross-check the original aggregate and instance-level results.
assert overall["Correct"].tolist() == [9025, 9020, 8167]
assert table1_confidence["Correct"].tolist() == [1331, 1812, 2587, 3295]
assert table2_transitions["Undiac → Wild Count"].tolist() == [8951, 5361, 69, 74]
assert table2_transitions["Undiac → Full Count"].tolist() == [6961, 4224, 1206, 2064]
assert table3_benefit_confidence["Full Beneficial Cases"].tolist() == [638, 371, 166, 31]
print("Original Phase 2 results verified from all 43,365 sample records.")
