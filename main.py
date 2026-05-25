from __future__ import annotations

import argparse
from pathlib import Path

from agents.orchestrator_agent import OrchestratorAgent
from tools.logging_tool import write_json_log
from tools.train_model_tool import train_and_export_model


def parse_args():
    parser = argparse.ArgumentParser(description="MeteoAgents weather forecast correction system")
    parser.add_argument("--input", default="data/input/Forecast_20260501_0000.csv", help="Path to new forecast CSV")
    parser.add_argument("--output", default="data/output/20260501_Daft_punk.csv", help="Path to final quantile CSV")
    parser.add_argument("--auto-approve", action="store_true", help="Skip human approval prompt for demos/tests")
    parser.add_argument("--train-first", action="store_true", help="Train/export the PyTorch model before inference")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs when --train-first is used")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_first:
        print("=== TRAINING REAL PYTORCH MODEL ===")
        train_report = train_and_export_model(epochs=args.epochs)
        print(train_report)
        write_json_log("main", "train_first", "success" if train_report.get("valid") else "failure", train_report)
        if not train_report.get("valid"):
            print("Training failed. Workflow stopped.")
            return

    orchestrator = OrchestratorAgent()
    result = orchestrator.run(
        input_path=Path(args.input),
        output_path=Path(args.output),
        require_approval=True,
        auto_approve=args.auto_approve,
    )
    print("\n=== FINAL STATUS ===")
    print("Workflow valid:", result.get("valid"))
    print("Output saved:", result.get("saved"))
    if result.get("output_path"):
        print("Output path:", result["output_path"])
    elif result.get("reports", {}).get("model_inference"):
        print("Model inference errors:", result["reports"]["model_inference"].get("errors", []))
    write_json_log("main", "finish_cli", "finished", result)


if __name__ == "__main__":
    main()
