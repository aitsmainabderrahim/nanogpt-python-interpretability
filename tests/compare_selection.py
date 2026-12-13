"""Replay the measured batches. Only the offline experiment reads these files."""
import ast
import json
import warnings
from pathlib import Path

from src.candidate_analysis import analyze
from src.selection import select


ROOT = Path(__file__).resolve().parents[1] / "results" / "metrics" / "nano_eval"


def metrics(code, prompt):
    report = analyze(code, prompt)
    nodes = list(ast.walk(ast.parse(code)))
    writes = any(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                 and isinstance(n.value, ast.Name) and n.value.id == "headers" for n in nodes)
    returns = any(isinstance(n, ast.Return) and isinstance(n.value, ast.Name)
                  and n.value.id == "headers" for n in nodes)
    return dict(unknown=report.unknown, risks=report.risks, warnings=report.warnings,
                writes_and_returns=writes and returns, code=code)


def replay():
    for path in sorted(ROOT.glob("*.json")):
        batch = json.loads(path.read_text(encoding="utf8"))
        prompt = batch["prompt"]
        code, status = select(batch["rows"], prompt)
        yield dict(model=batch["model"], seed=batch["seed"], trial=path.stem.startswith("trial"),
                   n=len(batch["rows"]), before=metrics(batch["before"], prompt),
                   after=metrics(code, prompt), status=status)


if __name__ == "__main__":
    warnings.simplefilter("ignore", SyntaxWarning)
    results = list(replay())
    if len(results) != 18:
        raise SystemExit(f"Expected 18 local batches in {ROOT}, got {len(results)}")
    for trial in (False, True):
        group = [r for r in results if r["trial"] == trial]
        for stage in ("before", "after"):
            print("trial", trial, stage, "N", sum(r["n"] for r in group))
            for key in ("unknown", "risks", "warnings", "writes_and_returns"):
                print(key, sum(bool(r[stage][key]) for r in group))
    (ROOT / "comparison.txt").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
