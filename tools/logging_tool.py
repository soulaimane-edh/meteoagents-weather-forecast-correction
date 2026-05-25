from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_json_log(
    agent: str,
    action: str,
    status: str,
    details: dict[str, Any] | None = None,
    log_path: str | Path = "logs/agent_logs.jsonl",
) -> None:
    """
    Append one JSON log line.
    Logging must NEVER crash the workflow.
    """

    try:
        path = Path(log_path)

        # create logs folder if not exists
        path.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "action": action,
            "status": status,
            "details": details or {},
        }

        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    except Exception as e:
        print(f"Logging warning: {repr(e)}")


# ==========================================
# Compatibility helper
# ==========================================
def log_action(agent, action, data=None):

    write_json_log(
        agent=agent,
        action=action,
        status="success",
        details=data or {},
    )