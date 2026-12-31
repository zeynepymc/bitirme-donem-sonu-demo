"""CLI runner for the unified 11-step End-of-Semester Jury Prototype."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unified.prototype_demo import run_11_step_jury_demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 11-step unified FL-IoT jury prototype.")
    parser.add_argument("--data-root", default=r"D:\fliot_data\processed", help="Path to preprocessed datasets.")
    parser.add_argument(
        "--profile",
        default="zeynep_relu_adam_asinh",
        choices=("zeynep_relu_adam_asinh", "kerem_tanh_sgd_asinh"),
        help="AE model/optimizer profile.",
    )
    parser.add_argument("--synthetic", action="store_true", help="Force deterministic synthetic fleet.")
    parser.add_argument("--n-devices", type=int, default=8, help="Number of heterogeneous nodes.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument(
        "--out",
        default=str(ROOT / "docs" / "demo_data" / "unified_11step.json"),
        help="Output summary JSON path.",
    )
    args = parser.parse_args()

    result = run_11_step_jury_demo(
        data_root=args.data_root,
        profile=args.profile,
        synthetic=bool(args.synthetic),
        n_devices=int(args.n_devices),
        seed=int(args.seed),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print(
        f"BIRLESIK 11 ADIMLI JURI PROTOTIPI | mod={result['data_mode']} | "
        f"profil={result['profile']} | sema={result['schema_id']} | "
        f"{result['steps_passed']}/{result['steps_total']} PASS ({result['elapsed_sec']}s)"
    )
    print("=" * 78)
    for s in result["steps"]:
        print(f"[{s['status']:4s}] {s['step']:02d}. {s['title']}")
    print("-" * 78)
    audit = result["rx_node_audit"]
    print(
        f"Ledger: {audit['ledger_status']} ({audit['ledger_peak_bytes']} B <= 524288 B) | "
        f"SQLite zincir: {audit['online_chain_length']} surum | "
        f"Makbuz: {audit['inbox_receipts']} | "
        f"Stale red: {audit['stale_base_rejected']} | "
        f"Karantina: {audit['quarantined_peers']}"
    )
    print(f"JSON kaydedildi: {out_path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
