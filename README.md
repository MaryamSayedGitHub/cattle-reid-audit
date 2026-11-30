# Audit project (step 1)

Run (from this folder):
    KIT=/path/to/CVCY-DBG2 bash run_all.sh        # Linux / Mac / Git-Bash
    $env:KIT="C:\path\CVCY-DBG2"; python src\audit_vendor.py; python src\open_set_preview.py   # Windows PowerShell

KIT = the folder that contains data/, embeddings/, vendor/.
Needs: python 3.9+, numpy, pandas, scikit-learn.
Outputs go to outputs/.
