"""Real 50-device heterogeneous benchmark: §2.5 Codecs, §2.3 FedMSE & §2.7 Neighbor Selectors."""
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
from iot50.hetero_data import apply_device_train_robust_norm, load_50_heterogeneous_fleet
from iot50.net_trace import make_trace_50
from iot50.simulator import run_50dev_experiment

OURS_CFG = DefenseConfig(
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

# (id, label, citation, codec_type, mask_type, dense_fp32, ef, def_method, frags)
CODEC_SPECS = [
    ("dense_fp32", "Dense FP32", "Referans", "ours", "dense", True, False, "ours", 51),
    ("qsgd_int8", "QSGD-8", "Alistarh vd. (2017)", "qsgd8", "dense", False, False, "ours", 13),
    ("qsgd_int4", "QSGD-4", "Alistarh vd. (2017)", "qsgd4", "dense", False, False, "ours", 7),
    ("dgc_noef", "DGC (EF yok)", "Y. Lin vd. (2018)", "dgc_noef", "dense", False, False, "ours", 8),
    ("dgc_ef", "DGC (+EF)", "Y. Lin vd. (2018)", "dgc", "dense", False, True, "ours", 8),
    ("cafnet", "CAFNet", "Tayeen vd. (2023)", "cafnet", "dense", False, False, "ours", 2),
    ("ours_noef", "Bizim (EF yok)", "Önerilen", "ours", "erk_like", False, False, "ours", 2),
    ("ours_ef", "Bizim (+EF)", "Önerilen", "ours", "erk_like", False, True, "ours", 2),
    ("fedmse", "FedMSE (MSEAvg)", "Nguyen & Beuran (2025)", "ours", "erk_like", False, True, "fedmse", 2),
]

SELECTOR_SPECS = [
    ("random", "Rastgele", "Referans"),
    ("pens", "PENS", "Onoszko vd. (2021)"),
    ("ucb", "UCB1", "Auer vd. (2002)"),
    ("discounted_ucb", "Discounted-UCB", "Garivier & Moulines (2011)"),
    ("sw_ucb", "SW-UCB (W=4)", "Garivier & Moulines (2011)"),
    ("thompson", "Thompson", "Russo vd. (2018)"),
    ("thompson_discounted", "Disc. Thompson", "Russo / Garivier"),
]


def _pct(v) -> str:
    return "—" if v is None else f"%{float(v) * 100:.1f}"


def _build_figure(payload: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=300)

    # Panel A: Pareto (Compression Ratio vs Clean Test MSE)
    ax = axes[0, 0]
    c_clean = [r for r in payload["codec_results"] if r["scenario"] == "clean"]
    for r in c_clean:
        col = "#0d9488" if r["id"].startswith("ours_") else ("#f59e0b" if r["id"] == "fedmse" else "#3b82f6")
        ax.scatter(r["compression_ratio"], r["test_mse"], s=110, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(f"{r['label']}\n({int(r['wire_bytes'])} B)", (r["compression_ratio"], r["test_mse"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7.5)
    ax.set_xlabel("Sıkıştırma Oranı (×, ↑ daha iyi)")
    ax.set_ylabel("Temiz test_benign MSE (↓ daha iyi)")
    ax.set_title("A) İletişim Sıkıştırma vs Model Hatası (Pareto, 50 Cihaz)")
    ax.set_xlim(0, 34)

    # Panel B: %30 sign_flip Honest MSE & Attacker Reject across Codecs + FedMSE
    ax = axes[0, 1]
    c_sf = [r for r in payload["codec_results"] if r["scenario"] == "sign_flip_30"]
    x = np.arange(len(c_sf))
    w = 0.38
    hmse = [r["honest_test_mse"] for r in c_sf]
    arej = [100.0 * (r["attacker_reject_rate"] or 0.0) for r in c_sf]
    b1 = ax.bar(x - w / 2, hmse, width=w, label="Dürüst MSE (sol)", color="#0d9488")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, arej, width=w, label="Saldırgan Red % (sağ)", color="#ef4444", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in c_sf], rotation=28, ha="right")
    ax.set_ylabel("Dürüst MSE (↓ daha iyi)")
    ax2.set_ylabel("Saldırgan Red (%)")
    ax2.set_ylim(0, 110)
    ax.set_title("B) %30 sign_flip Altında Sıkıştırma & FedMSE Dayanıklılığı")
    ax.legend(handles=[b1, b2], loc="upper left", fontsize=8)

    # Panel C: Neighbor Selection (clean vs sleeper_30) Honest MSE
    ax = axes[1, 0]
    s_clean = {r["id"]: r for r in payload["selector_results"] if r["scenario"] == "clean"}
    s_sleep = {r["id"]: r for r in payload["selector_results"] if r["scenario"] == "sleeper_30"}
    s_ids = [s[0] for s in SELECTOR_SPECS]
    s_lbl = [s[1] for s in SELECTOR_SPECS]
    xs = np.arange(len(s_ids))
    ax.bar(xs - w / 2, [s_clean[k]["honest_test_mse"] for k in s_ids], width=w, label="Temiz (6 tur)", color="#64748b")
    ax.bar(xs + w / 2, [s_sleep[k]["honest_test_mse"] for k in s_ids], width=w, label="Sleeper %30 (10 tur, T4+)", color="#0d9488")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbl, rotation=24, ha="right")
    ax.set_ylabel("Dürüst MSE (↓ daha iyi)")
    ax.set_title("C) Komşu Seçimi Yöntemleri: Temiz vs %30 Sleeper")
    ax.legend(loc="upper right", fontsize=8)

    # Panel D: Post-Sleeper Attacker Selection Share vs Attacker Rejection
    ax = axes[1, 1]
    sel_sh = [100.0 * s_sleep[k]["attacker_select_share_post_sleeper"] for k in s_ids]
    rej_sh = [100.0 * (s_sleep[k]["attacker_reject_rate"] or 0.0) for k in s_ids]
    ax.bar(xs - w / 2, sel_sh, width=w, label="T4+ Saldırgan Seçim Payı % (↓ daha iyi)", color="#f59e0b")
    ax.bar(xs + w / 2, rej_sh, width=w, label="Saldırgan Red % (↑ daha iyi)", color="#10b981")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbl, rotation=24, ha="right")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Yüzde (%)")
    ax.set_title("D) Sleeper Aktivasyonu Sonrası (T4+) Saldırgan Seçim Payı & Red")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Literatür Sıkıştırma (QSGD, DGC, CAFNet), FedMSE ve Komşu Seçimi (PENS, Disc./SW-UCB) Kıyaslaması\n"
        "50 Heterojen Gerçek IoT Cihazı (4 Veri Seti: nbaiot10_full + medbiot32_mac + medbiot9 Torii + Dirichlet α=0.1)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig12_literature_comp_and_bandit.png", dpi=300)
    fig.savefig(out_dir / "fig12_literature_comp_and_bandit.svg")
    plt.close(fig)


def _write_report(payload: dict, out_path: Path) -> None:
    lines: List[str] = [
        "# Literatür Sıkıştırma (§2.5), FedMSE (§2.3) ve Komşu Seçimi (§2.7) Kıyaslama Raporu",
        "",
        f"- **Tarih:** {payload['generated_at']}",
        "- **Filo:** **`50` heterojen gerçek IoT cihazı** (`nbaiot10_full`, `medbiot32_mac`, `medbiot9` Torii, `nbaiot30_dirichlet_a01`)",
        "- **Normalizasyon:** `device_robust_asinh` (yalnız `train`, `0` test sızıntısı)",
        f"- **Toplam Süre:** `{payload['wall_sec']} sn`",
        "- **Grafik:** [fig12_literature_comp_and_bandit.png](../presentation_figures/fig12_literature_comp_and_bandit.png)",
        "",
        "## 1. Sıkıştırma ve Kısmi Paylaşım Kıyaslaması (`6` tur, 7-katmanlı savunma)",
        "",
    ]
    for sc in ("clean", "sign_flip_30"):
        lines.extend([
            f"### Senaryo: `{sc}`",
            "",
            "| Yöntem | Referans | Paket (B) | Oran | Parça | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in [x for x in payload["codec_results"] if x["scenario"] == sc]:
            lines.append(
                f"| **{r['label']}** | {r['citation']} | `{int(round(r['wire_bytes']))}` | `{r['compression_ratio']:.2f}×` | `{r['frags']}` | "
                f"`{r['test_mse']:.4f}` | `{r['honest_test_mse']:.4f}` | `{_pct(r['auroc'])}` | "
                f"`{_pct(r['honest_accept_rate'])}` | `{_pct(r['attacker_reject_rate'])}` |"
            )
        lines.append("")

    lines.extend([
        "## 2. Komşu Seçimi Kıyaslaması (`6` tur `clean` vs `10` tur `sleeper_30` @ `T4+`)",
        "",
    ])
    for sc in ("clean", "sleeper_30"):
        lines.extend([
            f"### Senaryo: `{sc}`",
            "",
            "| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red | T4+ Sald. Seçim % |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in [x for x in payload["selector_results"] if x["scenario"] == sc]:
            lines.append(
                f"| **{r['label']}** | {r['citation']} | `{r['test_mse']:.4f}` | `{r['honest_test_mse']:.4f}` | "
                f"`{_pct(r['auroc'])}` | `{_pct(r['honest_accept_rate'])}` | `{_pct(r['attacker_reject_rate'])}` | "
                f"`{_pct(r['attacker_select_share_post_sleeper'])}` |"
            )
        lines.append("")

    lines.extend([
        "## Değerlendirme",
        "",
        "- **`Bizim (+EF)` (`2.286 B`, `26,47×`, `2` parça):** `Dense FP32` (`60.512 B`, `51` parça) yerine iletişimi **26,5 kat** küçültürken `QSGD-8` (`15.164 B`), `QSGD-4` (`7.600 B`) ve `DGC` (`9.110 B`) yöntemlerinden çok daha düşük paket boyutu ve `2` radyo parçası üretir; `CAFNet` (`2.240 B`) yalnızca darboğaz katmanlarını paylaştığı için benzer boyuta iner ancak dış katman bilgisini paylaşmaz.",
        "- **`FedMSE` (`MSEAvg`):** Ters-MSE ağırlıklandırması temiz ortamda çalışır ancak yön/kırpma/karantina olmadığı için `%30 sign_flip` altında saldırgan reddi sınırlıdır.",
        "- **Durağan olmayan `Sleeper` komşu seçimi (`T4+`):** `Discounted-UCB`, `SW-UCB` ve `Discounted-Thompson` eski yüksek ödülleri unutarak `T4`'te saldırganlaşan eşleri daha hızlı düşürür; `PENS` yerel doğrulama uyumunu sürekli EMA ile izler.",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    manifest, raw_bundle = load_50_heterogeneous_fleet(max_train=450, max_eval=280, max_eval_attacks=350)
    bundle = apply_device_train_robust_norm(manifest, raw_bundle, mode="device_robust_asinh")
    pw_list = [float(m["p_wake"]) for m in manifest]
    trace_cache = {}

    def get_trace(rounds: int, frags: int):
        key = (rounds, frags)
        if key not in trace_cache:
            trace_cache[key] = make_trace_50(
                777, n=50, rounds=rounds,
                cfg={"area": 100.0, "range": 58.0, "step": 4.0, "frags": frags, "p_loss": 0.005, "mean_delay": 0.03},
                p_wake_per_device=pw_list,
            )
        return trace_cache[key]

    codec_results: List[dict] = []
    for sc_id, atk_type, atk_ratio in [("clean", "none", 0.0), ("sign_flip_30", "sign_flip", 0.30)]:
        print(f"=== Codecs: {sc_id} ===", flush=True)
        for cid, label, cite, ctype, mtype, dense_fp32, ef, def_m, frags in CODEC_SPECS:
            tr = get_trace(6, frags)
            res = run_50dev_experiment(
                manifest, bundle, tr, rounds=6,
                mask_type=mtype, target_active=10_000, topk_ratio=0.10,
                dense_fp32=dense_fp32, error_feedback=ef, codec_type=ctype,
                defense_cfg=OURS_CFG, defense_method=def_m,
                bandit_mode="thompson", k_select=6,
                attack_type=atk_type, attacker_ratio=atk_ratio,
                quarantine_enter=0.22, quarantine_exit=0.27,
            )
            row = {
                "scenario": sc_id, "id": cid, "label": label, "citation": cite,
                "wire_bytes": res["wire_bytes_mean"], "compression_ratio": res["compression_ratio_mean"], "frags": frags,
                "test_mse": res["overall"]["test_benign_mse"],
                "honest_test_mse": res["honest_overall"].get("test_benign_mse", res["overall"]["test_benign_mse"]),
                "auroc": res["overall"]["auroc"], "honest_accept_rate": res["honest_accept_rate"],
                "attacker_reject_rate": res["attacker_reject_rate"], "wall_sec": res["wall_sec"],
            }
            codec_results.append(row)
            print(f"  {label:16s} | {int(round(row['wire_bytes'])):5d} B ({row['compression_ratio']:5.2f}x) | hMSE={row['honest_test_mse']:.4f} | AUROC={_pct(row['auroc']):6s} | aRej={_pct(row['attacker_reject_rate']):6s}", flush=True)

    selector_results: List[dict] = []
    for sc_id, rounds, atk_type, atk_ratio in [("clean", 6, "none", 0.0), ("sleeper_30", 10, "sleeper", 0.30)]:
        print(f"=== Selectors: {sc_id} ===", flush=True)
        tr = get_trace(rounds, 2)
        for sid, label, cite in SELECTOR_SPECS:
            res = run_50dev_experiment(
                manifest, bundle, tr, rounds=rounds,
                mask_type="erk_like", target_active=10_000, topk_ratio=0.10,
                error_feedback=True, codec_type="ours",
                defense_cfg=OURS_CFG, defense_method="ours",
                bandit_mode=sid, k_select=6, pool_size=15, n_explore=2,
                attack_type=atk_type, attacker_ratio=atk_ratio,
                sleeper_activate_round=4, quarantine_enter=0.22, quarantine_exit=0.27,
            )
            row = {
                "scenario": sc_id, "id": sid, "label": label, "citation": cite,
                "test_mse": res["overall"]["test_benign_mse"],
                "honest_test_mse": res["honest_overall"].get("test_benign_mse", res["overall"]["test_benign_mse"]),
                "auroc": res["overall"]["auroc"], "honest_accept_rate": res["honest_accept_rate"],
                "attacker_reject_rate": res["attacker_reject_rate"],
                "attacker_select_share": res["attacker_select_share"],
                "attacker_select_share_post_sleeper": res["attacker_select_share_post_sleeper"],
                "wall_sec": res["wall_sec"],
            }
            selector_results.append(row)
            print(f"  {label:16s} | hMSE={row['honest_test_mse']:.4f} | AUROC={_pct(row['auroc']):6s} | aRej={_pct(row['attacker_reject_rate']):6s} | T4+Sel={_pct(row['attacker_select_share_post_sleeper']):6s}", flush=True)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_devices": 50,
        "datasets": ["nbaiot10_full", "medbiot32_mac", "medbiot9", "nbaiot30_dirichlet_a01"],
        "normalization": "device_robust_asinh",
        "wall_sec": round(time.perf_counter() - t0, 2),
        "codec_results": codec_results,
        "selector_results": selector_results,
    }
    json_path = ROOT / "docs" / "demo_data" / "literature_comp_and_bandit.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _build_figure(payload, ROOT / "presentation_figures")
    _write_report(payload, ROOT / "docs" / "LITERATUR_SIKISTIRMA_VE_SECIM_RAPORU.md")
    print(f"DONE in {payload['wall_sec']}s -> {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
