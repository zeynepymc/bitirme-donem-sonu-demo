# Birleşik Dönem Sonu Prototipi (`bitirme-donem-sonu-demo`)

**Gazi Üniversitesi BM495/496 — Federe Öğrenme ile Kaynak Kısıtlı IoT Cihazlarında Anomali Tespiti**

Bu depo, **Kerem**'in yerel sürekli öğrenme / SQLite sürümleme / çift fazlı bellek defteri (`device_core/`) çekirdeği ile **Zeynep**'in 50 cihazlı merkeziyetsiz FL-IoT Docker mesh, sıkıştırma, Byzantine savunma, uyarlanabilir zamanlama ve canlı dashboard (`iot50/`, `dashboard/`) altyapısını **mevcut repolara dokunmadan** tek ve bağımsız bir prototipte birleştirir.

> 14 Ocak sunumu için hedeflenen **11 adımlı jüri senaryosu** gerçek `N-BaIoT` + `MedBIoT` verileriyle uçtan uca doğrulanmıştır (**11/11 PASS**, `0.484 sn`).

---

## Mimari

```text
bitirme-donem-sonu-demo/
├── device_core/            # Kerem'in saf Python + SQLite çekirdeği (Windows/Linux/Docker uyumlu)
│   ├── schema_views.py     # Ortak şema kilidi: aligned_80_jit (SHA-256: 210354d0...)
│   ├── model_contract.py   # Adapter sözleşmesi + register_adapter() genişletmesi
│   ├── versions.py         # Eklemeli SQLite History (initial, learn, gossip_merge, rollback)
│   ├── stream_core.py      # DeviceStream (değişmez ilk puan, gecikmeli onay, çakışma reddi)
│   ├── ledger.py           # Çift fazlı (training + merge) 512 KiB / 1 MiB bellek defteri
│   ├── local_handoff.py    # VersionedUpdate makbuz kutusu (LocalInbox)
│   ├── engine.py           # 3-şema x 2-kol doğrulama motoru
│   └── configs/sema_adaylari.json
├── iot50/                  # Zeynep'in 50 cihazlı FL-IoT mesh & savunma paketi
│   ├── numpy_ae.py         # Saf NumPy FP32 AE (80-64-32-8-32-64-80, 15.128 param)
│   ├── compression.py      # ERK-like ortak maske (10.000 aktif) + %10 top-k + int8 + EF (2.286 B)
│   ├── transport.py        # 90 KiB (92.160 B) sert sınırlı BoundedReassemblyBuffer
│   ├── defense.py          # Kırpma + gevşek kosinüs (quarantined_cosine_reject dahil) + trimmed mean + birleşik doğrulama
│   ├── trust_bandit.py     # Asimetrik güven, karantina/affetme, davranış değişimi, UCB/Thompson bandit
│   ├── alarm.py            # k-of-n ortak alarm (TTL + tekilleştirme + karantina dışlama)
│   ├── adaptive_scheduler.py # 6 seviyeli öncelik, single-writer sürüm koruması, WAITING<->ACTIVE
│   └── ...                 # container_worker, local_50proc_runner, simulator, hetero_data
├── unified/                # Gerçek entegrasyon katmanı (Kerem <-> Zeynep)
│   ├── ae_adapter.py       # Gerçek NumPyAutoencoder için Adapter (aligned_80_jit)
│   ├── node.py             # UnifiedIoTNode (SQLite History + Ledger + Gossip + Savunma + Scheduler)
│   └── prototype_demo.py   # 11 adımlı jüri senaryosu
├── dashboard/              # Canlı koyu tema web konsolu (http://localhost:8500)
├── scripts/
│   ├── run_unified_demo.py # 11 adımlı demo CLI çalıştırıcısı
│   └── ...                 # 50 Docker container & analiz betikleri
├── docs/
│   ├── ENTEGRASYON_RAPORU.md
│   ├── LITERATUR_SAVUNMA_KIYASLAMA_RAPORU.md
│   ├── LITERATUR_SIKISTIRMA_VE_SECIM_RAPORU.md
│   ├── HETEROJEN_GIRDI_ORTAK_CEKIRDEK_RAPORU.md
│   ├── ALTERNATIF_MODELLER_SNN_HDC_RAPORU.md
│   ├── FEDAVG_FEDMEDIAN_VE_SIFIR_GUN_RAPORU.md
│   ├── demo_data/unified_11step.json
│   ├── demo_data/literature_defense_comparison.json
│   ├── demo_data/literature_comp_and_bandit.json
│   ├── demo_data/hetero_schema_shared_core.json
│   ├── demo_data/snn_hdc_comparison.json
│   ├── demo_data/fed_and_zeroday.json
│   ├── MODEL_KARSILASTIRMA_RAPORU.md
│   ├── FALSE_REJECTION_RAPORU.md
│   ├── ADAPTIVE_SCHEDULING_RAPORU.md
│   ├── LINUX_FINAL_RAPORU.md
│   └── UYUMLULUK_PAKETI.md
├── presentation_figures/   # Sunum için fig1..fig15 (.png + .svg)
└── tests/                  # 89 test (30 iot50 + 7 Kerem + 8 birleşik + 12 savunma + 13 sıkıştırma/seçim + 8 heterojen şema + 5 SNN/HDC + 5 Fed/Sıfır-Gün)
```

---

## Hızlı Başlangıç (Windows)

```powershell
# 1) Tüm test paketini çalıştır (45/45 PASS)
& 'D:\fliot_env\venv311\Scripts\python.exe' -m pytest -v tests/

# 2) Gerçek N-BaIoT + MedBIoT verisiyle 11 adımlı jüri prototipini çalıştır
& 'D:\fliot_env\venv311\Scripts\python.exe' scripts/run_unified_demo.py --data-root D:/fliot_data/processed --n-devices 8 --out docs/demo_data/unified_11step.json

# 3) Canlı Dashboard'u başlat (http://localhost:8500)
& 'D:\fliot_env\venv311\Scripts\python.exe' dashboard/server.py
```

Sentetik mod (veri diski olmayan bilgisayarlarda — ör. Kerem / Arhan):

```bash
python scripts/run_unified_demo.py --synthetic --n-devices 8
```

---

## Linux / Docker (50 Sanal Cihaz)

```bash
bash scripts/setup_linux_docker.sh
bash scripts/run_docker_50.sh
bash scripts/run_jury_demo.sh
```

---

## Ekip İş Bölümü (14 Ocak Sunumu)

| Ekip Üyesi | Odak Alanı |
|---|---|
| **Kerem** | `device_core/` (SQLite sürüm geçmişi, rollback, çift fazlı `Ledger`, sürekli öğrenme kararlılığı) |
| **Zeynep** | `iot50/` (sıkıştırma `26,47×`, asimetrik güven/karantina, Byzantine savunma, `aligned_80_jit` uyumu) |
| **Arhan** | Ağ katmanı, 50 Docker container orkestrasyonu, yayın gecikmesi/paket kaybı ve canlı entegrasyon |

Ayrıntılı entegrasyon ve ölçüm sonuçları için: [docs/ENTEGRASYON_RAPORU.md](docs/ENTEGRASYON_RAPORU.md), [docs/LITERATUR_SAVUNMA_KIYASLAMA_RAPORU.md](docs/LITERATUR_SAVUNMA_KIYASLAMA_RAPORU.md) (`fig11`) ve [docs/LITERATUR_SIKISTIRMA_VE_SECIM_RAPORU.md](docs/LITERATUR_SIKISTIRMA_VE_SECIM_RAPORU.md) (`fig12`).
