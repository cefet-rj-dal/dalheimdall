"""Writes results/validation_status.xlsx: every method, its status and the
deviation statistics over the primary rows of its paper_comparison.csv."""
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

ORDER = ["mmqt", "eikmeans", "mcd", "psi", "onlinebcp", "indid", "cosine", "padd", "studd", "wwaggr", "greedyks",
         "iks", "qts"]
CODE_TARGET = {"cosine", "wwaggr"}
queue = (RESULTS / "queue.txt").read_text().splitlines() if (RESULTS / "queue.txt").exists() else []
running = {l.split()[-1] for l in queue if " start " in l} - {l.split()[-2] for l in queue if " end " in l}

rows = []
for m in ORDER:
    path = RESULTS / m / "paper_comparison.csv"
    row = {"Method": f"dfr_{m}", "Target": "Published code" if m in CODE_TARGET else "Article"}
    if path.exists():
        d = pd.read_csv(path)
        p = d[d.primary] if "primary" in d else d
        a = p.deviation_pct.abs().dropna()
        row.update({"Status": "Done", "Values": len(p), "Mean |dev| (%)": a.mean(), "Median |dev| (%)": a.median(),
                    "Max |dev| (%)": a.max(), "Within 10% (%)": (a <= 10).mean() * 100})
    else:
        row["Status"] = "Running" if m in running else "Queued"
    rows.append(row)
table = pd.DataFrame(rows, columns=["Method", "Status", "Target", "Values", "Mean |dev| (%)", "Median |dev| (%)",
                                    "Max |dev| (%)", "Within 10% (%)"])

out = RESULTS / "validation_status.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xl:
    table.to_excel(xl, sheet_name="Status", index=False)
    ws = xl.sheets["Status"]
    fills = {"Done": "C6EFCE", "Running": "FFEB9C", "Queued": "EDEDED"}
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 2).fill = PatternFill("solid", fgColor=fills[ws.cell(r, 2).value])
        for col in range(5, 9):
            ws.cell(r, col).number_format = "0.00"
    for i, w in enumerate([16, 10, 16, 8, 14, 14, 14, 14], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    n = ws.max_row + 2
    ws.cell(n, 1, "Deviation = 100 * (observed - target) / |target|, over the primary rows; "
                  "NaN (target 0) excluded.").font = Font(italic=True)
print(table.round(2).to_string(index=False))
print(out)
