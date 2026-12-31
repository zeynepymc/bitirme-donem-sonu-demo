"""Real benchmark: Centralized FedAvg/FedMedian (50 dev) + ClassifierHead (321p) Zero-Day Mirai/LOO (nbaiot10_full)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iot50.defense import DefenseConfig
from iot50.fed_baselines_and_zeroday import MIRAI_SUBTYPES, run_centralized_fl_50dev, run_zeroday_mirai_and_loo
from iot50.hetero_data import apply_device_train_robust_norm, load_50_heterogeneous_fleet
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment


def _pct(v) -> str:
    return "—" if v is None else f"%{float(v) * 100:.1f}"


def _build_figure(payload: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2), dpi=300)

    # Panel A: 50-dev Honest MSE (FedAvg vs FedMedian vs Ours Gossip)
    ax = axes[0, 0]
    scs = ["clean", "sign_flip_30", "alie_30"]
    sc_lbl = ["Temiz (%0)", "sign_flip (%30)", "ALIE (%30)"]
    x = np.arange(len(scs))
    w = 0.26
    fed = {(r["scenario"], r["method"]): r for r in payload["centralized_50dev"]}
    for off, m_id, lbl, col in [
        (-w, "fedavg", "FedAvg (Sunuculu)", "#ef4444"),
        (0.0, "fedmedian", "FedMedian (Sunuculu)", "#f59e0b"),
        (w, "ours_gossip", "Bizim Gossip (2.286 B)", "#0d9488"),
    ]:
        vals = [fed[(s, m_id)]["honest_overall"]["test_benign_mse"] for s in scs]
        ax.bar(x + off, vals, width=w, label=lbl, color=col)
    ax.set_xticks(x); ax.set_xticklabels(sc_lbl)
    ax.set_ylabel("Dürüst test_benign MSE (↓ daha iyi)")
    ax.set_title("A) 50 Heterojen Cihaz: FedAvg / FedMedian vs Gossip (MSE)")
    ax.legend(fontsize=8)

    # Panel B: Communication per client per round (Bytes)
    ax = axes[0, 1]
    m_ids = ["fedavg", "fedmedian", "ours_gossip"]
    m_lbls = ["FedAvg\n(Dense FP32)", "FedMedian\n(Dense FP32)", "Bizim Gossip\n(2.286 B, k=6)"]
    comm_vals = [fed[("clean", m)]["comm_per_client_round_bytes"] / 1024.0 for m in m_ids]
    bars = ax.bar(np.arange(3), comm_vals, color=["#ef4444", "#f59e0b", "#0d9488"])
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(m_lbls)
    ax.set_ylabel("İstemci Başı Tur İletişimi (KiB)")
    ax.set_title("B) Merkezi vs Merkeziyetsiz İletişim Maliyeti (KiB/cihaz/tur)")
    for b, v in zip(bars, comm_vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f} KiB", ha="center", va="bottom", fontsize=8.5)

    # Panel C: Zero-Day Mirai Family Holdout (ours_gossip backbone)
    ax = axes[1, 0]
    zd_og = payload["zeroday_mirai"]["backbones"]["ours_gossip"]["mirai_subtype_holdout"]
    st_lbls = [s.replace("mirai_", "") for s in MIRAI_SUBTYPES]
    xs = np.arange(len(MIRAI_SUBTYPES))
    ax.bar(xs - 0.18, [100.0 * zd_og[s]["clf_tpr"] for s in MIRAI_SUBTYPES], width=0.35, label="Sınıflandırıcı Başlık (321p)", color="#f59e0b")
    ax.bar(xs + 0.18, [100.0 * zd_og[s]["ae_tpr"] for s in MIRAI_SUBTYPES], width=0.35, label="Denetimsiz AE (15.128p)", color="#0d9488")
    ax.set_xticks(xs); ax.set_xticklabels(st_lbls)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Sıfır-Gün TPR (%)")
    ax.set_title("C) Sıfır-Gün Mirai Ailesi Holdout (0 Mirai Eğitim Satırı)")
    ax.legend(fontsize=8, loc="lower left")

    # Panel D: Single-Attack LOO (ours_gossip backbone)
    ax = axes[1, 1]
    loo_og = payload["zeroday_mirai"]["backbones"]["ours_gossip"]["mirai_subtype_loo"]
    ax.bar(xs - 0.18, [100.0 * loo_og[s]["clf_tpr"] for s in MIRAI_SUBTYPES], width=0.35, label="Sınıflandırıcı Başlık LOO", color="#3b82f6")
    ax.bar(xs + 0.18, [100.0 * loo_og[s]["ae_tpr"] for s in MIRAI_SUBTYPES], width=0.35, label="Denetimsiz AE", color="#0d9488")
    ax.set_xticks(xs); ax.set_xticklabels(st_lbls)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Tekil Saldırı LOO TPR (%)")
    ax.set_title("D) Tekil Saldırı Leave-One-Out (8 Cihaz / 40 Mirai Dosyası)")
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle(
        "Merkezi FedAvg / FedMedian (50 Cihaz) & Sıfır-Gün Mirai Holdout / LOO (nbaiot10_full)\n"
        "Saf NumPy — Sınıflandırıcı Başlık (8→32→1, 321 param) vs Denetimsiz Otoenkoder (15.128 param)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig15_fed_baselines_and_zeroday.png", dpi=300)
    fig.savefig(out_dir / "fig15_fed_baselines_and_zeroday.svg")
    plt.close(fig)


def _write_report(payload: dict, out_path: Path) -> None:
    lines: List[str] = [
        "# Merkezi `FedAvg` / `FedMedian` & Sıfır-Gün `Mirai` / LOO Raporu (Saf NumPy)",
        "",
        f"- **Tarih:** {payload['generated_at']}",
        "- **Bağımlılık:** Saf NumPy FP32 (PyTorch veya Flower zorunlu olmadan doğrudan bu repoda tekrar çalıştırılabilir).",
        f"- **Toplam Süre:** `{payload['wall_sec']} sn`",
        "- **Grafik:** [fig15_fed_baselines_and_zeroday.png](../presentation_figures/fig15_fed_baselines_and_zeroday.png)",
        "",
        "## 1. Merkezi `FedAvg` & `FedMedian` vs Bizim Gossip (50 Heterojen Cihaz, 4 Veri Seti)",
        "",
        "| Senaryo | Yöntem | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | İstemci/Tur İletişim | Sunucu Tepe RAM |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["centralized_50dev"]:
        srv_b = f"{r['server_peak_bytes'] / 1024:.1f} KiB" if r["server_peak_bytes"] else "0 (Sunucusuz)"
        lines.append(
            f"| `{r['scenario']}` | **{r['label']}** | `{r['honest_overall']['test_benign_mse']:.4f}` | "
            f"`{_pct(r['honest_overall']['auroc'])}` | `{_pct(r['honest_overall']['tpr'])}` | `{_pct(r['honest_overall']['fpr'])}` | "
            f"`{r['comm_per_client_round_bytes'] / 1024:.2f} KiB` | `{srv_b}` |"
        )

    zd = payload["zeroday_mirai"]
    lines.extend([
        "",
        f"## 2. Sıfır-Gün `Mirai` Ailesi Holdout & LOO (`{zd['n_mirai_devices']}` Cihaz, `{zd['n_mirai_files']}` Dosya)",
        "",
        f"- **Mirai içermeyen cihazlar (`undefined_no_mirai_in_dataset`, sıfır doldurulmadı):** `{', '.join(zd['undefined_no_mirai_in_dataset'])}`",
        "- **Sınıflandırıcı başlık:** `8 → 32 → 1` (`321` param = `1.284 B`), yalnız `benign + Gafgyt` ile eğitildi (`0` Mirai satırı).",
        "",
        "| AE Omurgası | Görülen Gafgyt CLF TPR / AUROC | **Sıfır-Gün Mirai CLF TPR / AUROC** | **Sıfır-Gün Mirai AE TPR / AUROC** |",
        "|---|---:|---:|---:|",
    ])
    for bb, data in zd["backbones"].items():
        hs = data["holdout_summary"]
        lines.append(
            f"| **`{bb}`** | `{_pct(hs['gaf_clf_tpr'])}` / `{_pct(hs['gaf_clf_auroc'])}` | "
            f"`{_pct(hs['mir_clf_tpr'])}` / `{_pct(hs['mir_clf_auroc'])}` | "
            f"**`{_pct(hs['mir_ae_tpr'])}` / `{_pct(hs['mir_ae_auroc'])}`** |"
        )
    lines.extend([
        "",
        "### Mirai Alt Türü Bazında Holdout & LOO (`ours_gossip` omurgası)",
        "",
        "| Alt Tür | Holdout CLF TPR / AUROC | Holdout AE TPR / AUROC | LOO CLF TPR / AUROC | LOO AE TPR / AUROC |",
        "|---|---:|---:|---:|---:|",
    ])
    ho = zd["backbones"]["ours_gossip"]["mirai_subtype_holdout"]
    lo = zd["backbones"]["ours_gossip"]["mirai_subtype_loo"]
    for ms in MIRAI_SUBTYPES:
        lines.append(
            f"| `{ms}` | `{_pct(ho[ms]['clf_tpr'])}` / `{_pct(ho[ms]['clf_auroc'])}` | "
            f"**`{_pct(ho[ms]['ae_tpr'])}` / `{_pct(ho[ms]['ae_auroc'])}`** | "
            f"`{_pct(lo[ms]['clf_tpr'])}` / `{_pct(lo[ms]['clf_auroc'])}` | "
            f"**`{_pct(lo[ms]['ae_tpr'])}` / `{_pct(lo[ms]['ae_auroc'])}`** |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    manifest, raw_bundle = load_50_heterogeneous_fleet(max_train=450, max_eval=280, max_eval_attacks=350)
    bundle = apply_device_train_robust_norm(manifest, raw_bundle, mode="device_robust_asinh")
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace = make_trace_50(777, n=50, rounds=6, cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03}, p_wake_per_device=pw_list)
    ours_cfg = DefenseConfig(use_clip=True, clip_tau=10.0, use_cosine=True, cos_min=0.0, use_single_val=True, rel_tol=0.05, use_trimmed_mean=True, trim_beta=0.20, use_trust=True, use_combined_val=True, combined_rel_tol=0.05, mix_w=0.10, total_ext_weight=0.15, use_low_trust_budget=True)

    centralized_rows: List[dict] = []
    for sc_id, atk_type, atk_ratio in [("clean", "none", 0.0), ("sign_flip_30", "sign_flip", 0.30), ("alie_30", "alie", 0.30)]:
        print(f"=== 50-dev Baselines: {sc_id} ===", flush=True)
        for strat, label in [("fedavg", "FedAvg (Sunuculu)"), ("fedmedian", "FedMedian (Sunuculu)")]:
            r = run_centralized_fl_50dev(manifest, bundle, strategy=strat, rounds=6, attack_type=atk_type, attacker_ratio=atk_ratio)
            r.update({"scenario": sc_id, "method": strat, "label": label})
            centralized_rows.append(r)
            print(f"  {label:22s} | hMSE={r['honest_overall']['test_benign_mse']:.4f} | AUROC={_pct(r['honest_overall']['auroc']):6s} | {r['comm_per_client_round_bytes']/1024:.1f} KiB/dev/r", flush=True)

        rg = run_50dev_experiment(manifest, bundle, trace, rounds=6, mask_type="erk_like", target_active=10_000, error_feedback=True, defense_cfg=ours_cfg, bandit_mode="thompson", k_select=6, attack_type=atk_type, attacker_ratio=atk_ratio, quarantine_enter=0.22, quarantine_exit=0.27)
        centralized_rows.append({
            "scenario": sc_id, "method": "ours_gossip", "label": "Bizim Gossip (2.286 B)",
            "comm_per_client_round_bytes": round(rg["wire_bytes_mean"] * 6.0, 1),
            "server_peak_bytes": 0,
            "overall": rg["overall"], "honest_overall": rg["honest_overall"], "wall_sec": rg["wall_sec"],
        })
        print(f"  {'Bizim Gossip (2.286 B)':22s} | hMSE={rg['honest_overall']['test_benign_mse']:.4f} | AUROC={_pct(rg['honest_overall']['auroc']):6s} | {rg['wire_bytes_mean']*6/1024:.1f} KiB/dev/r", flush=True)

    print("=== Zero-Day Mirai Holdout & LOO (8 nbaiot10_full devices) ===", flush=True)
    zd = run_zeroday_mirai_and_loo(backbones=("local", "fedavg", "fedmedian", "ours_gossip"), rounds=6, max_train=500, max_eval=300)
    for bb, d in zd["backbones"].items():
        hs = d["holdout_summary"]
        print(f"  [{bb:11s}] Mirai CLF={_pct(hs['mir_clf_tpr'])}/{_pct(hs['mir_clf_auroc'])} | AE={_pct(hs['mir_ae_tpr'])}/{_pct(hs['mir_ae_auroc'])}", flush=True)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "centralized_50dev": centralized_rows,
        "zeroday_mirai": zd,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    json_path = ROOT / "docs" / "demo_data" / "fed_and_zeroday.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _build_figure(payload, ROOT / "presentation_figures")
    _write_report(payload, ROOT / "docs" / "FEDAVG_FEDMEDIAN_VE_SIFIR_GUN_RAPORU.md")
    print(f"DONE in {payload['wall_sec']}s -> {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
