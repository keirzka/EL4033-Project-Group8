"""summary.csv -> LaTeX tabular for the report: report/tables/main_results.tex (\\input from main.tex)."""
import argparse
import csv
import os

NAMES = {"residual_thresh": "Residual thr.", "ekf_chi2": r"EKF+$\chi^2$", "aekf_cusum": "AEKF+CUSUM", "cnn1d": "1D-CNN", "lstm": "LSTM"}


def f(r, k, nd=2):
    m, s = float(r[f"{k}_mean"]), float(r[f"{k}_std"])
    return "--" if m != m else f"${m:.{nd}f}\\pm{s:.{nd}f}$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/tables/summary.csv")
    ap.add_argument("--out", default="report/tables/main_results.tex")
    ap.add_argument("--scenarios", default="S2,S3,S5")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.summary)))
    want = a.scenarios.split(",")
    lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
             r"Scenario & Detector & TPR & Delay med. [ms] & FAR [/min] & Isolation acc. & Macro-F1\\", r"\midrule"]
    for sc in want:
        for r in (r for r in rows if r["scenario"] == sc):
            lines.append(f"{sc} & {NAMES.get(r['detector'], r['detector'])} & {f(r, 'tpr')} & {f(r, 'delay_median_ms', 0)} & "
                         f"{f(r, 'far_per_min')} & {f(r, 'iso_acc')} & {f(r, 'macro_f1')}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
