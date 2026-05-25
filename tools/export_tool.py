from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def export_dataframe(df: pd.DataFrame, output_path: str | Path) -> tuple[Path | None, dict[str, Any]]:
    """Save a dataframe to CSV and report the result."""
    path = Path(output_path)
    report: dict[str, Any] = {
        "tool": "export_tool",
        "valid": False,
        "errors": [],
        "warnings": [],
        "output_path": str(path),
        "rows_saved": 0,
        "columns_saved": [],
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        if not path.exists():
            report["errors"].append(f"CSV was not created: {path.resolve()}")
            return None, report
        report["rows_saved"] = int(len(df))
        report["columns_saved"] = list(df.columns)
        report["valid"] = True
        return path, report
    except Exception as e:
        report["errors"].append(f"Unexpected export error: {repr(e)}")
        return None, report
