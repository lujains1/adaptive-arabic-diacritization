"""Reproduce Table 4: confidence-only routing vs Adaptive Selective.
Retrospective evaluation using frozen predictions; no additional GPU inference.
The same budget matches the number of questions, not measured runtime.
"""
import pandas as pd
from common import ANALYSIS, WORK, CONFIG, read_csv, save_csv


def routing_ablation(df):
    assert len(df) == CONFIG["final_size"] and df.ID.is_unique
    tau = CONFIG["threshold"]
    # All methods use the same Selective input and the same scores.
    adaptive = df.Top2_Margin.lt(tau) & df.eligible.eq(1)
    assert adaptive.astype(int).equals(df.trigger_pass2.astype(int))
    budget = int(adaptive.sum())
    assert budget == 622

    # For equal margins, use ID as a deterministic tie-breaker.
    ranked = df.assign(Numeric_ID=df.ID.astype(int)).sort_values(
        ["Top2_Margin", "Numeric_ID"], kind="stable"
    )
    same_budget = df.ID.isin(ranked.head(budget).ID)
    same_threshold = df.Top2_Margin.lt(tau)
    assert int(same_budget.sum()) == budget

    # Gold is accessed only after routing masks have been constructed.
    gold = df.Answer_Key
    baseline_correct = df.Undiac_Prediction.eq(gold)
    fixed_correct = df.Fixed_Prediction.eq(gold)
    beneficial = ~baseline_correct & fixed_correct
    assert int(beneficial.sum()) == 614
    assert df.loc[same_threshold & ~adaptive, "Undiac_Prediction"].equals(
        df.loc[same_threshold & ~adaptive, "Fixed_Prediction"]
    )
    rows = []
    for name, routed in [
        ("Confidence-only (Same Threshold)", same_threshold),
        ("Confidence-only (Same Budget)", same_budget),
        ("Adaptive Selective (Ours)", adaptive),
    ]:
        prediction = df.Undiac_Prediction.where(~routed, df.Fixed_Prediction)
        if name == "Adaptive Selective (Ours)":
            assert prediction.equals(df.Adaptive_Prediction)
        correct = prediction.eq(gold)
        n = len(df)
        triggered = int(routed.sum())
        tp = int((routed & beneficial).sum())
        fp = triggered - tp
        fn = int((~routed & beneficial).sum())
        tn = n - tp - fp - fn
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * precision * recall / (precision + recall)
        recovered = int((~baseline_correct & correct).sum())
        harmed = int((baseline_correct & ~correct).sum())
        rows.append({
            "Routing_Strategy": name,
            "Triggered": triggered,
            "Trigger_Rate_%": 100 * triggered / n,
            "Correct": int(correct.sum()),
            "Accuracy_%": 100 * correct.mean(),
            "Recovered": recovered,
            "Harmed": harmed,
            "Net_Change": recovered - harmed,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision_%": 100 * precision,
            "Recall_%": 100 * recall,
            "F1_%": 100 * f1,
        })
    result = pd.DataFrame(rows)
    assert result.Triggered.tolist() == [635, 622, 622]
    assert result.Correct.tolist() == [7651, 7650, 7651]
    assert result.Recovered.tolist() == [113, 111, 113]
    assert result.Harmed.tolist() == [105, 104, 105]
    return result


def main():
    df = read_csv(WORK / "evaluation/fixed_selective_per_question_final.csv")
    result = routing_ablation(df)
    path = ANALYSIS / "routing_ablation/routing_ablation.csv"
    if path.exists():
        pd.testing.assert_frame_equal(result, read_csv(path), rtol=1e-12, atol=1e-12)
    save_csv(result, WORK / "routing_ablation/routing_ablation.csv")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
