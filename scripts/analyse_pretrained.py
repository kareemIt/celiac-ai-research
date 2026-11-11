import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/c/Users/karee/celiac cure")
from src.evaluation.metrics import classification, per_class

SB = "/home/kareem/wichka_sb"
d = pd.read_csv(f"{SB}/out/predictions.csv")
rep = json.load(open(f"{SB}/out/report.json"))
rows = []
for name in ("training_cols", "features_py_cols"):
    p = d[f"p_{name}"].to_numpy()
    y = d.y.to_numpy()
    m, pc = classification(y, p), per_class(y, p, 0.5)
    rows.append({"features": name, "n": len(y), "n_active": int(y.sum()),
                 "auroc": m["auroc"], "pr_auc": m["auprc"],
                 "balanced_accuracy": pc["balanced_accuracy"], "sensitivity": pc["sensitivity"],
                 "specificity": pc["specificity"], "fpr": pc["fpr"], "fnr": pc["fnr"],
                 "accuracy": pc["accuracy"], "mcc": pc["mcc"],
                 "tp": pc["tp"], "fn": pc["fn"], "fp": pc["fp"], "tn": pc["tn"],
                 "estimators_fitted": rep["estimators_fitted"], "algorithm": rep["algorithm"]})
out = pd.DataFrame(rows)
P = "/mnt/c/Users/karee/celiac cure/results"
out.to_csv(f"{P}/pretrained_evaluation.csv", index=False)
d.to_csv(f"{P}/pretrained_predictions.csv", index=False)
pd.Series(rep).to_frame("value").to_csv(f"{P}/pretrained_model_report.csv")
pd.set_option("display.width", 220, "display.max_columns", 40)
print(out[["features", "n", "n_active", "auroc", "pr_auc", "balanced_accuracy", "sensitivity",
           "specificity", "tp", "fn", "fp", "tn"]].round(3).to_string(index=False))
a, b = d.p_training_cols.to_numpy(), d.p_features_py_cols.to_numpy()
print()
print("effect of the features.py bug on the same 299 molecules:")
print("  mean |probability difference|      %.4f" % np.mean(np.abs(a - b)))
print("  max  |probability difference|      %.4f" % np.max(np.abs(a - b)))
print("  molecules whose hard label flips   %d of %d"
      % (int(((a >= .5) != (b >= .5)).sum()), len(a)))
print("  spearman between the two scorings  %.4f" % pd.Series(a).corr(pd.Series(b), method="spearman"))
print("  AUROC with training cols %.4f vs features.py cols %.4f  (delta %+.4f)"
      % (out.auroc[0], out.auroc[1], out.auroc[1] - out.auroc[0]))
