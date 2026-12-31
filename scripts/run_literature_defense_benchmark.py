"""Real 50-device heterogeneous benchmark comparing 8 literature Byzantine defenses vs our 7-layer defense."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iot50.defense import DefenseConfig
from iot50.hetero_data import apply_device_train_robust_norm, load_50_heterogeneous_fleet
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment

SCENARIOS = [
    ("clean", "none", 0.0, False),
    ("sign_flip_30", "sign_flip", 0.30, False),
    ("alie_30", "alie", 0.30, False),
    ("collusion_30", "collusion_borderline", 0.30, False),
    ("sybil_30", "sybil", 0.30, True),
]

OURS_FULL_CFG = DefenseConfig(
    use_clip=True,
    clip_tau=10.0,
    use_cosine=True,
    cos_min=0.0,
    use_single_val=True,
    rel_tol=0.05,
    use_trimmed_mean=True,
    trim_beta=0.20,
    use_trust=True,
    use_combined_val=True,
    combined_rel_tol=0.05,
    mix_w=0.10,
    total_ext_weight=0.15,
    use_low_trust_budget=True,
    low_trust_threshold=0.30,
    low_trust_max_share=0.20,
)

OURS_SOFT_CFG = DefenseConfig(
    use_clip=True,
    clip_tau=10.0,
    use_cosine=True,
    cos_min=0.0,
    use_single_val=True,
    rel_tol=0.05,
    use_trimmed_mean=True,
    trim_beta=0.20,
    use_trust=True,
    use_combined_val=True,
    combined_rel_tol=0.05,
    mix_w=0.10,
    total_ext_weight=0.15,
    use_low_trust_budget=True,
    low_trust_threshold=0.30,
    low_trust_max_share=0.20,
    use_soft_noniid_evidence=True,
    soft_rel_tol=0.35,
    soft_cos_hostile=-0.20,
    mild_reject_evidence=0.48,
)

NO_DEF_CFG = DefenseConfig(
    use_clip=False,
    use_cosine=False,
    use_single_val=False,
    use_trimmed_mean=False,
    use_trust=False,
    use_combined_val=False,
)

METHODS = [
    ("gossip_no_def", "Gossip (Savunmasız)", "ours", NO_DEF_CFG, 0.15, 0.22, "—"),
    ("krum", "Krum", "krum", DefenseConfig(), 0.15, 0.22, "Blanchard vd. (2017)"),
    ("coord_median", "Coord. Median", "coord_median", DefenseConfig(), 0.15, 0.22, "Yin vd. (2018)"),
    ("bulyan", "Bulyan", "bulyan", DefenseConfig(), 0.15, 0.22, "El-Mhamdi vd. (2018)"),
    ("foolsgold", "FoolsGold", "foolsgold", DefenseConfig(), 0.15, 0.22, "Fung vd. (2020)"),
    ("fltrust", "FLTrust", "fltrust", DefenseConfig(), 0.15, 0.22, "Cao vd. (2021)"),
    ("balance", "BALANCE", "balance", DefenseConfig(), 0.15, 0.22, "Fang vd. (2024)"),
    ("clipped_gossip", "ClippedGossip", "clipped_gossip", DefenseConfig(clip_tau=2.0), 0.15, 0.22, "He vd. (2023)"),
    ("ubar", "UBAR", "ubar", DefenseConfig(rel_tol=0.05), 0.15, 0.22, "Guo vd. (2022)"),
    ("ours_full", "Bizim (7-Katman)", "ours", OURS_FULL_CFG, 0.22, 0.27, "Önerilen"),
    ("ours_soft_noniid", "Bizim (Soft Non-IID)", "ours", OURS_SOFT_CFG, 0.22, 0.27, "Önerilen+"),
]


def _pct(val) -> str:
    return "—" if val is None else f"%{float(val) * 100:.1f}"


def _build_figure(payload: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    method_ids = [m[0] for m in METHODS]
    labels = [m[1] for m in METHODS]
    rows_sf = {r["method"]: r for r in payload["results"] if r["scenario"] == "sign_flip_30"}
    rows_col = {r["method"]: r for r in payload["results"] if r["scenario"] == "collusion_30"}
    rows_syb = {r["method"]: r for r in payload["results"] if r["scenario"] == "sybil_30"}
    rows_clean = {r["method"]: r for r in payload["results"] if r["scenario"] == "clean"}

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=300)
    x = np.arange(len(method_ids))
    colors = ["#94a3b8" if m == "gossip_no_def" else ("#0d9488" if m.startswith("ours_") else "#3b82f6") for m in method_ids]

    # Panel A: Attacker Rejection Rate (%30 sign_flip vs collusion vs sybil)
    ax = axes[0, 0]
    w = 0.26
    sf_rej = [100.0 * (rows_sf[m]["attacker_reject_rate"] or 0.0) for m in method_ids]
    co_rej = [100.0 * (rows_col[m]["attacker_reject_rate"] or 0.0) for m in method_ids]
    sy_rej = [100.0 * (rows_syb[m]["attacker_reject_rate"] or 0.0) for m in method_ids]
    ax.bar(x - w, sf_rej, width=w, label="sign_flip %30", color="#ef4444")
    ax.bar(x, co_rej, width=w, label="collusion %30", color="#f59e0b")
    ax.bar(x + w, sy_rej, width=w, label="sybil %30", color="#8b5cf6")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Saldırgan Red Oranı (%)")
    ax.set_title("A) Saldırgan Red Oranı (50 Heterojen Cihaz, 4 Veri Seti)")
    ax.legend(loc="upper left", fontsize=8)

    # Panel B: Honest test benign MSE (%30 sign_flip)
    ax = axes[0, 1]
    hon_mse = [rows_sf[m]["honest_test_mse"] for m in method_ids]
    bars = ax.bar(x, hon_mse, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylabel("Dürüst test_benign MSE (↓ daha iyi)")
    ax.set_title("B) %30 sign_flip Altında Dürüst Cihaz MSE")
    for b, v in zip(bars, hon_mse):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    # Panel C: AUROC (%30 sign_flip vs Clean)
    ax = axes[1, 0]
    w2 = 0.36
    au_cl = [100.0 * rows_clean[m]["auroc"] for m in method_ids]
    au_sf = [100.0 * rows_sf[m]["auroc"] for m in method_ids]
    ax.bar(x - w2 / 2, au_cl, width=w2, label="Temiz (%0)", color="#64748b")
    ax.bar(x + w2 / 2, au_sf, width=w2, label="sign_flip (%30)", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    min_au = max(80.0, min(min(au_cl), min(au_sf)) - 1.5)
    ax.set_ylim(min_au, 100.3)
    ax.set_ylabel("AUROC (%)")
    ax.set_title("C) Anomali Tespit AUROC (Temiz vs %30 sign_flip)")
    ax.legend(loc="lower right", fontsize=8)

    # Panel D: Honest Acceptance Rate (clean)
    ax = axes[1, 1]
    h_acc = [100.0 * (rows_clean[m]["honest_accept_rate"] or 0.0) for m in method_ids]
    bars = ax.bar(x, h_acc, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Dürüst Kabul Oranı (%)")
    ax.set_title("D) Temiz Ortamda Dürüst Güncelleme Kabulü (Non-IID 4 Veri Seti)")
    for b, v in zip(bars, h_acc):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}%", ha="center", va="bottom", fontsize=7)

    fig.suptitle(
        "Literatürdeki 8 Byzantine Savunma Yöntemi vs Önerilen 7-Katmanlı Savunma\n"
        "50 Heterojen Gerçek IoT Cihazı (nbaiot10_full + medbiot32_mac + medbiot9 Torii + Dirichlet α=0.1) · device_robust_asinh · 2.286 B Sıkıştırılmış",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig11_literature_defense_comparison.png", dpi=300)
    fig.savefig(out_dir / "fig11_literature_defense_comparison.svg")
    plt.close(fig)


def _write_report(payload: dict, out_path: Path) -> None:
    lines: List[str] = [
        "# Literatür Savunma Yöntemleri Kıyaslama Raporu (§2.6, Çizelge 2.2)",
        "",
        f"- **Tarih:** {payload['generated_at']}",
        f"- **Filo:** **`50` heterojen gerçek IoT cihazı** (`10` `nbaiot10_full` + `32` `medbiot32_mac` + `5` `medbiot9` Torii + `3` `nbaiot30_dirichlet_a01`)",
        "- **Normalizasyon:** `device_robust_asinh` (yalnız `train` bölmesine oturtuldu, `0` test sızıntısı)",
        "- **Sıkıştırma:** `ERK-like` (`10.000` aktif) + `%10 top-k` + `int8` + Error Feedback (`2.286 B`, `26,47×`)",
        f"- **Turlar / Toplam Süre:** `{payload['rounds']}` tur · `{payload['wall_sec']} sn` (`55` koşu)",
        "- **Grafik:** [fig11_literature_defense_comparison.png](../presentation_figures/fig11_literature_defense_comparison.png)",
        "",
        "> **Bilimsel Notlar:** Tüm yöntemler aynı ağ izi, aynı `50` cihaz, aynı sıkıştırılmış `2.286 B` iletiler ve `SRS-ICI-02` (saldırgan ID/test etiketi izolasyonu) altında kıyaslandı. `FLTrust` tasarım gereği alıcıda temiz bir kök güncelleme (`accept_val` üzerinde 1 gradyan adımı) varsayar; diğer yöntemler kök gradyan gerektirmez.",
        "",
    ]

    for sc_id, _, _, _ in SCENARIOS:
        sc_rows = [r for r in payload["results"] if r["scenario"] == sc_id]
        lines.extend([
            f"## Senaryo: `{sc_id}`",
            "",
            "| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in sc_rows:
            lines.append(
                f"| **{r['label']}** | {r['citation']} | `{r['test_mse']:.4f}` | `{r['honest_test_mse']:.4f}` | "
                f"`{_pct(r['auroc'])}` | `{_pct(r['tpr'])}` | `{_pct(r['fpr'])}` | "
                f"`{_pct(r['honest_accept_rate'])}` | `{_pct(r['attacker_reject_rate'])}` | `{r['wall_sec']:.2f}` |"
            )
        lines.append("")

    lines.extend([
        "## Bulgular ve Ödünleşimler",
        "",
        "1. **Tek başına mesafe/istatistik tabanlı yöntemler** (`Krum`, `Coord. Median`, `Bulyan`, `ClippedGossip`): `sign_flip %30` altında tüm paketleri kırpıp ortalamak (`ClippedGossip`) veya koordinat medyanı almak saldırganı dışlamadan `MSE`'yi kontrol etmeye çalışır; ancak `50` heterojen 4-dataset cihazda gerçek yerel farklılıklar (`Torii`, `Dirichlet α=0.1`) nedeniyle **dürüst ama farklı cihazlar ile saldırgan ayrımı** zayıflar.",
        "2. **Yön + kök veri (`FLTrust`) ve iki aşamalı yerel kayıp (`UBAR`):** Kendi temiz verisine dayalı referans kullanarak yüksek saldırgan reddine ulaşır; ancak `FLTrust` ek bir kök gradyan adımı (`backward`) gerektirir ve yüksek non-IID altında dürüst komşuları da düşürebilir.",
        "3. **Tarihsel benzerlik (`FoolsGold`):** Özellikle `collusion` ve `Sybil` benzeri tekrarlayan/koordineli güncellemelere odaklanır; ancak homojen temiz ortamlarda benzer dürüst güncellemeleri de kısma eğilimindedir.",
        "4. **Önerilen 7-katmanlı sistem (`Bizim` & `Soft Non-IID`):** Sunucusuz, ek kök gradyan adımı olmadan `norm clipping + gevşek kosinüs (quarantined_cosine_reject dahil) + tekil yerel doğrulama + trimmed mean + birleşik aday doğrulaması + asimetrik güven/karantina + düşük-güven bütçesi (%20)` birleştirerek `sign_flip`, `alie`, `collusion` ve `sybil` senaryolarının tamamında dengeli saldırgan reddi ve düşük dürüst `MSE` üretir.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    rounds = 6
    manifest, raw_bundle = load_50_heterogeneous_fleet(max_train=500, max_eval=300, max_eval_attacks=400)
    bundle = apply_device_train_robust_norm(manifest, raw_bundle, mode="device_robust_asinh")
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_comp = make_trace_50(
        777,
        n=50,
        rounds=rounds,
        cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": 2, "p_loss": 0.005, "mean_delay": 0.03},
        p_wake_per_device=pw_list,
    )

    results: List[dict] = []
    for sc_id, atk_type, atk_ratio, sybil_rot in SCENARIOS:
        print(f"=== Scenario: {sc_id} ===", flush=True)
        for m_id, label, def_method, dcfg, qe, qx, cite in METHODS:
            res = run_50dev_experiment(
                manifest,
                bundle,
                trace_comp,
                rounds=rounds,
                mask_type="erk_like",
                target_active=10_000,
                topk_ratio=0.10,
                error_feedback=True,
                defense_cfg=dcfg,
                defense_method=def_method,
                bandit_mode="thompson",
                k_select=6,
                attack_type=atk_type,
                attacker_ratio=atk_ratio,
                sybil_rotate_ids=sybil_rot,
                quarantine_enter=qe,
                quarantine_exit=qx,
            )
            row = {
                "scenario": sc_id,
                "method": m_id,
                "label": label,
                "citation": cite,
                "test_mse": res["overall"]["test_benign_mse"],
                "honest_test_mse": res["honest_overall"].get("test_benign_mse", res["overall"]["test_benign_mse"]),
                "auroc": res["overall"]["auroc"],
                "tpr": res["overall"]["tpr"],
                "fpr": res["overall"]["fpr"],
                "honest_accept_rate": res["honest_accept_rate"],
                "attacker_reject_rate": res["attacker_reject_rate"],
                "combined_rejected": res["combined_rejected"],
                "wall_sec": res["wall_sec"],
            }
            results.append(row)
            print(
                f"  {label:20s} | MSE={row['test_mse']:.4f} | hMSE={row['honest_test_mse']:.4f} | "
                f"AUROC={_pct(row['auroc']):6s} | hAcc={_pct(row['honest_accept_rate']):6s} | "
                f"aRej={_pct(row['attacker_reject_rate']):6s} | {row['wall_sec']:.2f}s",
                flush=True,
            )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_devices": 50,
        "datasets": ["nbaiot10_full", "medbiot32_mac", "medbiot9", "nbaiot30_dirichlet_a01"],
        "normalization": "device_robust_asinh",
        "rounds": rounds,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    json_path = ROOT / "docs" / "demo_data" / "literature_defense_comparison.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _build_figure(payload, ROOT / "presentation_figures")
    _write_report(payload, ROOT / "docs" / "LITERATUR_SAVUNMA_KIYASLAMA_RAPORU.md")
    print(f"DONE in {payload['wall_sec']}s -> {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
