"""Holm correction of the consecutive-time-point ANOVA p-values (Figure 3).

The per-section data are not needed: the raw p-values of the four consecutive comparisons
(2-4, 4-8, 8-12, 12-16 weeks) of each metric are read from the saved outputs of
"Histology cuts data.ipynb" and corrected within each metric.

usage: python holm_correction.py "<path to Histology cuts data.ipynb>"
"""
import json, re, sys
import numpy as np

nb = json.load(open(sys.argv[1]))
text = "".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []))
names = {"TotArea": "cystic area proportion", "NumCysts": "cysts per mm2",
         "MeanArea": "mean cyst area", "Eccent": "eccentricity"}
for key, name in names.items():
    m = re.search(rf"anova{key}TempResults:\s*\[([^\]]*)\]", text)
    p = np.array([float(x) for x in m.group(1).split(",")])
    order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    print(f"{name:24s} raw {np.round(p, 4)}  Holm {np.round(adj, 4)}")
