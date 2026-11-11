"""Score their shipped celiac_clf.joblib. Runs ONLY inside the sandbox; never in the project env.

Two feature pipelines, because Phase 1 found they disagree:
  training_cols   the 457 bit indices and 210 descriptor names taken from the header of
                  clf_celiac_desc_fing_data.csv -- the matrix the model was actually trained on.
  features_py     512 bits less the 55 in their utils/features.py all_drops list, plus
                  Descriptors._descList in order -- what their web server feeds the model.
The gap between the two columns is what their deployed bug costs a user of their site.

Their scaler is not saved, so it is rebuilt exactly as utils/prediction.py rebuilds it: fit on the
75% stratified split of their committed matrix at random_state=1.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
SB = sys.argv[1] if len(sys.argv) > 1 else "."
FEATURES_PY_DROPS = [330, 342, 2, 3, 16, 36, 40, 51, 64, 81, 87, 103, 112, 117, 141, 142, 161, 166,
                     186, 194, 209, 233, 236, 238, 248, 265, 280, 284, 290, 294, 297, 312, 341, 351,
                     369, 371, 372, 379, 386, 402, 403, 410, 416, 417, 428, 439, 443, 447, 460, 479,
                     480, 491, 504, 506, 509]

matrix = pd.read_csv(f"{SB}/clf_celiac_desc_fing_data.csv")
cols = list(matrix.columns[:-1])
train_bits = [int(c) for c in cols if c.isdigit()]
train_desc = [c for c in cols if not c.isdigit()]
fp_drops_keep = sorted(set(range(512)) - set(FEATURES_PY_DROPS))
all_desc = [n for n, _ in Descriptors._descList]
fn = dict(Descriptors._descList)

report = {"rdkit_descriptors_available": len(all_desc),
          "their_matrix_descriptors": len(train_desc),
          "training_bits": len(train_bits), "features_py_bits": len(fp_drops_keep),
          "bits_features_py_gets_wrong": len(set(fp_drops_keep) - set(train_bits))}

# Their scaler, rebuilt as utils/prediction.py does it.
X_all, y_all = matrix.iloc[:, :-1].values, matrix.iloc[:, -1].values
X_tr, _X_te, _y_tr, _y_te = train_test_split(X_all, y_all, test_size=0.25, stratify=y_all,
                                             random_state=1)
scaler = StandardScaler().fit(X_tr)

model = joblib.load(f"{SB}/celiac_clf.joblib")
report["model_class"] = type(model).__name__
report["algorithm"] = getattr(model, "algorithm", None)
report["n_estimators_param"] = getattr(model, "n_estimators", None)
report["estimators_fitted"] = len(getattr(model, "estimators_", []))
report["base_estimator"] = type(getattr(model, "estimator_", None)).__name__
report["learning_rate"] = getattr(model, "learning_rate", None)
report["n_features_in"] = int(getattr(model, "n_features_in_", -1))

data = pd.read_csv(f"{SB}/input.csv")
rows = []
for smiles in data.smiles:
    mol = Chem.MolFromSmiles(smiles)
    bits = np.array(AllChem.RDKFingerprint(mol, maxPath=5, fpSize=512))
    desc_named = [fn[n](mol) for n in train_desc]
    desc_listed = [fn[n](mol) for n in all_desc]
    rows.append((np.concatenate([bits[train_bits], desc_named]),
                 np.concatenate([bits[fp_drops_keep], desc_listed])))
X_train_cols = np.vstack([r[0] for r in rows]).astype(float)
X_fpy_cols = np.vstack([r[1] for r in rows]).astype(float)
report["training_cols_shape"] = list(X_train_cols.shape)
report["features_py_cols_shape"] = list(X_fpy_cols.shape)

out = pd.DataFrame({"smiles": data.smiles, "y": data.y})
for name, X in (("training_cols", X_train_cols), ("features_py_cols", X_fpy_cols)):
    if X.shape[1] != report["n_features_in"]:
        report[f"{name}_error"] = f"{X.shape[1]} features, model expects {report['n_features_in']}"
        continue
    Z = scaler.transform(X)
    out[f"p_{name}"] = model.predict_proba(Z)[:, 1]
    out[f"pred_{name}"] = model.predict(Z)
out.to_csv(f"{SB}/out/predictions.csv", index=False)
with open(f"{SB}/out/report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print(f"\nwrote {SB}/out/predictions.csv  ({len(out)} molecules)")
