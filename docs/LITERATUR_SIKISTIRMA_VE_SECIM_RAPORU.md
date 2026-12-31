# Literatür Sıkıştırma (§2.5), FedMSE (§2.3) ve Komşu Seçimi (§2.7) Kıyaslama Raporu

- **Tarih:** 2026-12-31T13:52:49+0300
- **Filo:** **`50` heterojen gerçek IoT cihazı** (`nbaiot10_full`, `medbiot32_mac`, `medbiot9` Torii, `nbaiot30_dirichlet_a01`)
- **Normalizasyon:** `device_robust_asinh` (yalnız `train`, `0` test sızıntısı)
- **Toplam Süre:** `148.1 sn`
- **Grafik:** [fig12_literature_comp_and_bandit.png](../presentation_figures/fig12_literature_comp_and_bandit.png)

## 1. Sıkıştırma ve Kısmi Paylaşım Kıyaslaması (`6` tur, 7-katmanlı savunma)

### Senaryo: `clean`

| Yöntem | Referans | Paket (B) | Oran | Parça | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense FP32** | Referans | `60512` | `1.00×` | `51` | `0.0851` | `0.0851` | `%99.6` | `%20.6` | `—` |
| **QSGD-8** | Alistarh vd. (2017) | `15160` | `3.99×` | `13` | `0.0850` | `0.0850` | `%99.6` | `%20.6` | `—` |
| **QSGD-4** | Alistarh vd. (2017) | `7596` | `7.97×` | `7` | `0.0854` | `0.0854` | `%99.6` | `%20.4` | `—` |
| **DGC (EF yok)** | Y. Lin vd. (2018) | `9110` | `6.64×` | `8` | `0.0851` | `0.0851` | `%99.6` | `%18.5` | `—` |
| **DGC (+EF)** | Y. Lin vd. (2018) | `9110` | `6.64×` | `8` | `0.0850` | `0.0850` | `%99.6` | `%20.1` | `—` |
| **CAFNet** | Tayeen vd. (2023) | `2240` | `27.01×` | `2` | `0.0857` | `0.0857` | `%99.6` | `%12.8` | `—` |
| **Bizim (EF yok)** | Önerilen | `2286` | `26.47×` | `2` | `0.1057` | `0.1057` | `%99.3` | `%24.6` | `—` |
| **Bizim (+EF)** | Önerilen | `2286` | `26.47×` | `2` | `0.1058` | `0.1058` | `%99.3` | `%24.0` | `—` |
| **FedMSE (MSEAvg)** | Nguyen & Beuran (2025) | `2286` | `26.47×` | `2` | `0.1275` | `0.1275` | `%99.4` | `%100.0` | `—` |

### Senaryo: `sign_flip_30`

| Yöntem | Referans | Paket (B) | Oran | Parça | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense FP32** | Referans | `60512` | `1.00×` | `51` | `0.0856` | `0.0746` | `%99.6` | `%21.4` | `%94.4` |
| **QSGD-8** | Alistarh vd. (2017) | `15160` | `3.99×` | `13` | `0.0856` | `0.0747` | `%99.6` | `%20.6` | `%94.5` |
| **QSGD-4** | Alistarh vd. (2017) | `7596` | `7.97×` | `7` | `0.0853` | `0.0742` | `%99.6` | `%20.3` | `%91.3` |
| **DGC (EF yok)** | Y. Lin vd. (2018) | `9110` | `6.64×` | `8` | `0.0853` | `0.0742` | `%99.6` | `%19.5` | `%92.0` |
| **DGC (+EF)** | Y. Lin vd. (2018) | `9110` | `6.64×` | `8` | `0.0853` | `0.0742` | `%99.6` | `%21.4` | `%92.0` |
| **CAFNet** | Tayeen vd. (2023) | `2240` | `27.01×` | `2` | `0.0854` | `0.0743` | `%99.6` | `%13.1` | `%92.1` |
| **Bizim (EF yok)** | Önerilen | `2286` | `26.47×` | `2` | `0.1052` | `0.1008` | `%99.3` | `%25.6` | `%86.2` |
| **Bizim (+EF)** | Önerilen | `2286` | `26.47×` | `2` | `0.1053` | `0.1009` | `%99.3` | `%24.9` | `%86.2` |
| **FedMSE (MSEAvg)** | Nguyen & Beuran (2025) | `2286` | `26.47×` | `2` | `0.1417` | `0.1482` | `%99.3` | `%100.0` | `%0.0` |

## 2. Komşu Seçimi Kıyaslaması (`6` tur `clean` vs `10` tur `sleeper_30` @ `T4+`)

### Senaryo: `clean`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red | T4+ Sald. Seçim % |
|---|---|---:|---:|---:|---:|---:|---:|
| **Rastgele** | Referans | `0.1060` | `0.1060` | `%99.3` | `%23.3` | `—` | `%0.0` |
| **PENS** | Onoszko vd. (2021) | `0.1060` | `0.1060` | `%99.3` | `%24.1` | `—` | `%0.0` |
| **UCB1** | Auer vd. (2002) | `0.1060` | `0.1060` | `%99.3` | `%24.0` | `—` | `%0.0` |
| **Discounted-UCB** | Garivier & Moulines (2011) | `0.1060` | `0.1060` | `%99.3` | `%24.0` | `—` | `%0.0` |
| **SW-UCB (W=4)** | Garivier & Moulines (2011) | `0.1060` | `0.1060` | `%99.3` | `%24.0` | `—` | `%0.0` |
| **Thompson** | Russo vd. (2018) | `0.1058` | `0.1058` | `%99.3` | `%24.0` | `—` | `%0.0` |
| **Disc. Thompson** | Russo / Garivier | `0.1058` | `0.1058` | `%99.3` | `%24.0` | `—` | `%0.0` |

### Senaryo: `sleeper_30`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | Dürüst Kabul | Saldırgan Red | T4+ Sald. Seçim % |
|---|---|---:|---:|---:|---:|---:|---:|
| **Rastgele** | Referans | `0.0767` | `0.0666` | `%99.6` | `%17.8` | `%88.4` | `%26.4` |
| **PENS** | Onoszko vd. (2021) | `0.0749` | `0.0641` | `%99.6` | `%19.4` | `%85.7` | `%24.9` |
| **UCB1** | Auer vd. (2002) | `0.0750` | `0.0642` | `%99.6` | `%18.2` | `%86.0` | `%25.6` |
| **Discounted-UCB** | Garivier & Moulines (2011) | `0.0748` | `0.0641` | `%99.6` | `%18.5` | `%85.9` | `%25.2` |
| **SW-UCB (W=4)** | Garivier & Moulines (2011) | `0.0750` | `0.0642` | `%99.6` | `%18.2` | `%86.0` | `%25.6` |
| **Thompson** | Russo vd. (2018) | `0.0765` | `0.0663` | `%99.6` | `%19.2` | `%87.8` | `%25.3` |
| **Disc. Thompson** | Russo / Garivier | `0.0765` | `0.0663` | `%99.6` | `%19.3` | `%88.0` | `%26.1` |

## Değerlendirme

- **`Bizim (+EF)` (`2.286 B`, `26,47×`, `2` parça):** `Dense FP32` (`60.512 B`, `51` parça) yerine iletişimi **26,5 kat** küçültürken `QSGD-8` (`15.160 B`), `QSGD-4` (`7.596 B`) ve `DGC` (`9.110 B`) yöntemlerinden çok daha düşük paket boyutu ve `2` radyo parçası üretir.
- **`CAFNet` (`2.240 B`, `27,01×`, `2` parça):** Yalnızca darboğaz katmanlarını paylaşıp dış katmanları yerelde tuttuğu için heterojen `50` cihazda `sign_flip_30` altında **`hMSE = 0,0743` / `AUROC = %99,6` / `aRej = %92,1`** ile çok güçlü bir sonuç verdi (Adım 3'teki ortak çekirdek + yerel giriş/çıkış fikrini doğrudan destekler!).
- **`FedMSE` (`MSEAvg`):** Ters-MSE ağırlıklandırması yön/kırpma/karantina olmadığı için `%30 sign_flip` altında **`hMSE = 0,1482`, `aRej = %0,0`** verdi.
- **Durağan olmayan `Sleeper` komşu seçimi (`T4+`):** `PENS` (`hMSE = 0,0641`, `T4+Sel = %24,9`), `Discounted-UCB` (`0,0641`, `%25,2`), `UCB1` (`0,0642`) ve `SW-UCB` (`0,0642`), `Rastgele` seçimin (`0,0666`, `%26,4`) önüne geçti.
