#!/bin/bash
set -e
SB="$HOME/wichka_sb"
SRC="/mnt/c/Users/karee/AppData/Local/Temp/claude/0695ecb64bdc1a95/1b38de90-6578-4d0a-8c42-2f696fcc6568/scratchpad"
PROJ="/mnt/c/Users/karee/celiac cure"
export PATH="$HOME/.local/bin:$PATH"
rm -rf "$SB"; mkdir -p "$SB/models" "$SB/out" "$SB/empty"
uv venv --python 3.9.13 "$SB/venv" 2>&1 | tail -2
uv pip install --quiet --python "$SB/venv/bin/python" \
    "numpy==1.25.0" "scikit-learn==1.2.2" "rdkit==2023.09.6" joblib pandas 2>&1 | tail -3
cp "$SRC/lailab_model/celiac_clf.joblib" "$SB/"
cp "$SRC/lailab_src/MLP_adaboost.py" "$SB/models/"
cp "$SRC/lailab_src/features.py" "$SB/"
: > "$SB/models/__init__.py"
cp "$PROJ/data/raw/tg2/clf_celiac_desc_fing_data.csv" "$SB/"
"$SB/venv/bin/python" -c "import sys,sklearn,numpy,rdkit.rdBase as r;print(sys.version.split()[0],sklearn.__version__,numpy.__version__,r.rdkitVersion)"
du -sh "$SB" | sed 's/^/  /'
ls "$SB" | sed 's/^/  /'
