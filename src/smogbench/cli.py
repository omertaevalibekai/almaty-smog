"""Command line: `smogbench <command>` (or `python -m smogbench <command>`)."""

import argparse
import json
import sys
from pathlib import Path

from .config import CITIES, DATA_DIR, MODELS_DIR, RESULTS_DIR, ROOT


def _model_paths(args):
    paths = [Path(p) for p in args] if args else sorted(MODELS_DIR.glob("*.py"))
    return [p for p in paths if p.suffix == ".py" and not p.name.startswith("_")]


def _write_leaderboard():
    from .scoring import leaderboard

    (ROOT / "LEADERBOARD.md").write_text(leaderboard(), encoding="utf-8")


def _row(r):
    cells = " | ".join(
        f"{s['mae']:.2f} · {s['dirty_caught']}/{s['dirty_days']} · {s['false_alarms']} · "
        f"{s['mae_minus_persistence_95ci']}"
        for s in r["cities"].values()
    )
    return f"| `{r['name']}`{' (оракул)' if r['oracle'] else ''} | {r['mean_skill']:+.3f} | {cells} |"


def cmd_score(a):
    from .scoring import save, score_model

    rows = []
    for p in _model_paths(a.models):
        print(f"scoring {p.name} ...", flush=True)
        result, preds = score_model(p)
        rows.append(result)
        if not a.no_save:
            save(result, preds)
    if not a.no_save:
        _write_leaderboard()
    head = (
        "| Модель | Средний skill | "
        + " | ".join(f"{CITIES[c]['name']}: MAE · поймано · ложн. · 95% ДИ ΔMAE" for c in CITIES)
        + " |"
    )
    table = "\n".join([head, "|" + "---|" * (2 + len(CITIES))] + [_row(r) for r in rows])
    print(table)
    if a.report:
        Path(a.report).write_text(table + "\n", encoding="utf-8")


def cmd_verify_results(a):
    from .scoring import compare, score_model

    failed = []
    lines = []
    for p in _model_paths(a.models):
        fresh, _ = score_model(p)
        committed_path = RESULTS_DIR / "models" / f"{fresh['name']}.json"
        if not committed_path.exists():
            lines.append(f"- `{fresh['name']}`: нет сохранённого результата (новая модель)")
            continue
        problems = compare(json.loads(committed_path.read_text(encoding="utf-8")), fresh)
        if problems:
            failed.append(fresh["name"])
            lines.append(f"- `{fresh['name']}`: **не воспроизводится**: " + "; ".join(problems))
        else:
            lines.append(f"- `{fresh['name']}`: воспроизводится")
    text = "\n".join(lines)
    print(text)
    if a.report:
        Path(a.report).write_text(text + "\n", encoding="utf-8")
    if failed:
        sys.exit(1)


def cmd_snapshot(a):
    from .data import make_snapshot

    print("sha256", make_snapshot(Path(a.out)))


def cmd_verify_data(_):
    from .data import verify

    bad = verify()
    print("data OK" if not bad else f"MISMATCH: {bad}")
    sys.exit(1 if bad else 0)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="smogbench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download raw data from the original sources (slow)")
    f.add_argument("cities", nargs="*")
    f.set_defaults(func=lambda a: __import__("smogbench.data", fromlist=["fetch"]).fetch(a.cities or None))
    sub.add_parser("download-data", help="download and verify the frozen data snapshot").set_defaults(
        func=lambda a: __import__("smogbench.data", fromlist=["download_snapshot"]).download_snapshot()
    )
    sub.add_parser("verify-data", help="check data checksums against the manifest").set_defaults(func=cmd_verify_data)
    s = sub.add_parser("snapshot", help="pack data/raw into a reproducible tar.gz")
    s.add_argument("out")
    s.set_defaults(func=cmd_snapshot)
    sc = sub.add_parser("score", help="score model files (default: all in models/)")
    sc.add_argument("models", nargs="*")
    sc.add_argument("--no-save", action="store_true", help="do not write results/ and LEADERBOARD.md")
    sc.add_argument("--report", help="also write the markdown table to this file")
    sc.set_defaults(func=cmd_score)
    v = sub.add_parser("verify-results", help="re-run models and compare with committed results")
    v.add_argument("models", nargs="*")
    v.add_argument("--report")
    v.set_defaults(func=cmd_verify_results)
    sub.add_parser("leaderboard", help="regenerate LEADERBOARD.md").set_defaults(func=lambda a: _write_leaderboard())
    sub.add_parser("figures", help="regenerate results/figures").set_defaults(
        func=lambda a: print(__import__("smogbench.plots", fromlist=["all_figures"]).all_figures())
    )
    a = ap.parse_args(argv)
    if (
        a.cmd not in ("fetch", "download-data", "snapshot")
        and not (DATA_DIR / "almaty").exists()
        and a.cmd in ("score", "verify-results", "verify-data")
    ):
        sys.exit(f"no data in {DATA_DIR}: run `smogbench download-data` first")
    a.func(a)


if __name__ == "__main__":
    main()
