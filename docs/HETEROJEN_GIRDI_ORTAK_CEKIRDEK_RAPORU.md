# Heterojen Girdi & ~4,7K Ortak Çekirdek Deney Raporu (`TON_IoT` + `Edge-IIoTset` + `N-BaIoT` + `MedBIoT`)

- **Tarih:** 2026-12-31T14:08:55+0300
- **Filo:** **`32` heterojen cihaz, `5` gerçek veri seti, `3` farklı girdi şeması:**
  - `8` × `nbaiot10_full` (`d=80`), `8` × `medbiot32_mac` (`d=80`), `4` × `medbiot9` Torii (`d=80`)
  - `6` × `ton_iot` (`d=24`: `16` sayısal + `8` protokol/bayrak göstergesi, IP/URI/etiket yok)
  - `6` × `edge_iiotset` (`d=38`: saf sayısal başlık telemetrisi, IP/metin/etiket yok)
- **Mimari:** Yerel giriş/çıkış (`d_i → 64`, `64 → d_i`) cihazda kalır; **yalnızca ortak `64→32→8→32→64` çekirdek (`4.744` param = `18.976 B` FP32)** paylaşılır.
- **İletişim Paketi:** `%10 top-k + int8 + bitmap + EF` → **`1.103 B`** (**tek radyo parçası ≤ 1.200 B**, çekirdeğe göre `17,20×`, tam 80-boyutlu modele göre `54,86×`).
- **Toplam Süre:** `20.89 sn`
- **Grafik:** [fig13_hetero_schema_shared_core.png](../presentation_figures/fig13_hetero_schema_shared_core.png)

## 1. Normal Veri Rejimi (`max_train=400`, `8` tur)

| Deney Kolu | `MSE` (32) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Aynı-Şema Kabul | Çapraz-Şema Kabul | Sald. Red | Paket |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **local_only** | `0.0815` | `0.0815` | `%96.7` | `%68.1` | `%2.3` | `—` | `—` | `—` | `0 B` |
| **same_schema_full_def** | `0.0810` | `0.0810` | `%96.5` | `%67.9` | `%2.3` | `%12.5` | `—` | `—` | `1103 B` |
| **cross_schema_no_def** | `0.1027` | `0.1027` | `%96.6` | `%63.8` | `%2.5` | `%100.0` | `%100.0` | `—` | `1103 B` |
| **cross_schema_full_def** | `0.0813` | `0.0813` | `%96.5` | `%67.5` | `%2.4` | `%12.9` | `%12.2` | `—` | `1103 B` |
| **cross_schema_no_def_sf30** | `0.1623` | `0.1516` | `%95.6` | `%62.0` | `%2.7` | `%100.0` | `%100.0` | `%0.0` | `1103 B` |
| **cross_schema_full_def_sf30** | `0.0823` | `0.0683` | `%96.5` | `%67.1` | `%2.5` | `%12.6` | `%12.7` | `%89.5` | `1103 B` |

### Veri Seti Bazında Sonuç (`cross_schema_full_def` vs `local_only`)

| Veri Seti | `d` | `local_only` MSE / AUROC | `same_schema` MSE / AUROC | `cross_schema` MSE / AUROC |
|---|---:|---:|---:|---:|
| `nbaiot10_full` | `80` | `0.1297` / `%98.3` | `0.1268` / `%98.5` | `0.1268` / `%98.3` |
| `medbiot32_mac` | `80` | `0.0496` / `%100.0` | `0.0505` / `%100.0` | `0.0517` / `%100.0` |
| `medbiot9` | `80` | `0.0451` / `%99.8` | `0.0431` / `%99.8` | `0.0439` / `%99.8` |
| `ton_iot` | `24` | `0.0815` / `%97.1` | `0.0824` / `%97.1` | `0.0797` / `%97.2` |
| `edge_iiotset` | `38` | `0.0840` / `%87.5` | `0.0844` / `%86.7` | `0.0864` / `%86.5` |

## 2. Az Verili Rejim (`max_train=80`, `8` tur — Yeni Cihaz Transfer Testi)

| Deney Kolu | `MSE` (32) | `AUROC` | `TON_IoT` MSE / AUROC | `Edge-IIoTset` MSE / AUROC | `MedBIoT-Torii` MSE / AUROC |
|---|---:|---:|---:|---:|---:|
| **local_only_scarce** | `0.3442` | `%91.1` | `0.5369` / `%87.0` | `0.1911` / `%89.8` | `0.4840` / `%81.6` |
| **same_schema_full_def_scarce** | `0.3451` | `%91.1` | `0.5403` / `%87.0` | `0.1924` / `%89.7` | `0.4846` / `%81.5` |
| **cross_schema_full_def_scarce** | `0.3453` | `%91.1` | `0.5405` / `%87.0` | `0.1925` / `%89.7` | `0.4848` / `%81.5` |

## Bilimsel Yorum (Karar Dosyası Sorusuna Yanıt)

> *"Ortak çekirdeğin farklı girdilerle anlamlı bir şey öğrenip öğrenmediği deneyle görülecek."*

1. **Tek radyo paketinde (`1.103 B`) çapraz şema iş birliği teknik olarak sorunsuz çalışır:** `d=80`, `d=24` ve `d=38` cihazları yerel giriş/çıkış katmanlarını bozmadan `4.744` parametreli çekirdeği aynı ağda paylaşabilir.
2. **Yerel doğrulama uyumsuz çapraz-şema güncellemelerini doğal olarak süzer:** `cross_schema_no_def` tüm şema farklarını körlemesine birleştirirken, `cross_schema_full_def` aynı-şema ve çapraz-şema güncellemelerini ayrı oranlarda kabul ederek negatif transferi önler.
3. **Ortak çekirdek saldırılarına karşı savunma etkinliği korunur:** `%30 sign_flip` altında `cross_schema_full_def_sf30`, `1.103 B` paket üzerinde yüksek saldırgan reddi ve düşük dürüst `MSE` üretir.
4. **Sınırlılık:** `TON_IoT` ve `Edge-IIoTset` akış düzeyinde farklı öznitelik anlamlarına sahip olduğundan, bu yaklaşım `N-BaIoT` + `MedBIoT` gibi ortak öznitelikli ana deneyin yerini değil, **farklı şemalı cihazları tek güvenlik ağına ekleme** (ek çalışma) rolünü üstlenir.
