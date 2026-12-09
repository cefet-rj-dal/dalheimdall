"""Writes results/validation_status.xlsx from results/percentage_error_rows.csv
(run percentage_error.py first):

* Summary: one row per method, with the percentage error
  100 * (observed - article) / |article| over its primary rows, and the same
  statistic for the R heimdall validation on the rows where it reported a value;
* All values: every compared number (primary and sensitivity rows), with the
  article value, the dalheimdall value, the R heimdall value and both errors.

Usage: python develop/validation/status_xlsx.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

ORDER = ["mmqt", "eikmeans", "mcd", "psi", "onlinebcp", "indid", "cosine", "padd", "studd", "wwaggr", "greedyks",
         "iks", "qts"]
CODE_TARGET = {"cosine", "wwaggr"}
HEADER_FILL = PatternFill("solid", fgColor="305496")
GOOD, FAIR, BAD = (PatternFill("solid", fgColor=c) for c in ("C6EFCE", "FFEB9C", "FFC7CE"))

data = pd.read_csv(RESULTS / "percentage_error_rows.csv")
data["primary"] = data["primary"].astype(bool)

rows = []
for m in ORDER:
    part = data[data.method == f"dfr_{m}"]
    prim = part[part.primary]
    e = prim.error_pct.dropna()
    both = prim.dropna(subset=["error_pct", "heimdall_error_pct"])
    rows.append({
        "Method": f"dfr_{m}",
        "Target": "Published code" if m in CODE_TARGET else "Article",
        "Status": "Done" if len(part) else "Missing",
        "Values compared": len(prim),
        "Values with %": len(e),
        "Mean error (%)": e.mean(),
        "Mean |error| (%)": e.abs().mean(),
        "Median |error| (%)": e.abs().median(),
        "Max |error| (%)": e.abs().max(),
        "Within 5% (%)": (e.abs() <= 5).mean() * 100 if len(e) else np.nan,
        "Within 10% (%)": (e.abs() <= 10).mean() * 100 if len(e) else np.nan,
        "Rows with R value": len(both),
        "Python mean |error| on those rows (%)": both.error_pct.abs().mean() if len(both) else np.nan,
        "R heimdall mean |error| on those rows (%)": both.heimdall_error_pct.abs().mean() if len(both) else np.nan,
        "Sensitivity rows": int((~part.primary).sum()),
    })
summary = pd.DataFrame(rows)

values = data.assign(primary=np.where(data.primary, "Yes", "No"))[
    ["method", "experiment", "metric", "paper", "observed", "error_pct", "heimdall", "heimdall_error_pct",
     "primary", "note"]]
values.columns = ["Method", "Experiment", "Metric", "Article", "dalheimdall (Python)", "Error (%)",
                  "heimdall (R)", "R error (%)", "Primary", "Note"]
values["Method"] = pd.Categorical(values["Method"], [f"dfr_{m}" for m in ORDER], ordered=True)
values = values.sort_values("Method", kind="stable")


def style(ws, widths, number_cols, error_cols):
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 45
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for col in number_cols:
        for r in range(2, ws.max_row + 1):
            ws.cell(r, col).number_format = "0.00"
    for col in error_cols:
        letter = get_column_letter(col)
        rng = f"{letter}2:{letter}{ws.max_row}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="between", formula=["-5", "5"], fill=GOOD))
        ws.conditional_formatting.add(rng, CellIsRule(operator="between", formula=["-10", "10"], fill=FAIR))
        ws.conditional_formatting.add(rng, CellIsRule(operator="notBetween", formula=["-10", "10"], fill=BAD))
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions


out = RESULTS / "validation_status.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xl:
    summary.to_excel(xl, sheet_name="Summary", index=False)
    ws = xl.sheets["Summary"]
    style(ws, [16, 15, 9, 10, 10, 11, 11, 11, 11, 10, 10, 10, 14, 14, 11], range(6, 12), [])
    for col in (13, 14):
        for r in range(2, ws.max_row + 1):
            ws.cell(r, col).number_format = "0.00"
    for col in (7, 8):  # mean / median |error|
        letter = get_column_letter(col)
        rng = f"{letter}2:{letter}{ws.max_row}"
        ws.conditional_formatting.add(rng, CellIsRule(operator="lessThanOrEqual", formula=["5"], fill=GOOD))
        ws.conditional_formatting.add(rng, CellIsRule(operator="between", formula=["5", "10"], fill=FAIR))
        ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["10"], fill=BAD))
    ws.auto_filter.ref = None
    n = ws.max_row + 2
    for k, text in enumerate([
        "Error = 100 * (observed - article) / |article|, over the primary rows of each method; "
        "rows whose article value is 0 have no percentage.",
        "cosine and wwaggr: the article prints no reproducible number; the target is its published code.",
        "R heimdall columns: same statistic for the R validation, on the primary rows where it reported a value.",
        "Colours: green <= 5%, yellow 5-10%, red > 10% (mean and median |error|).",
    ]):
        ws.cell(n + k, 1, text).font = Font(italic=True)

    values.to_excel(xl, sheet_name="All values", index=False)
    ws = xl.sheets["All values"]
    style(ws, [16, 48, 52, 11, 12, 10, 11, 10, 8, 60], [4, 5, 6, 7, 8], [6, 8])
    for r in range(2, ws.max_row + 1):
        ws.cell(r, 10).alignment = Alignment(wrap_text=False)

with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(summary.round(2).to_string(index=False))
print(out)
