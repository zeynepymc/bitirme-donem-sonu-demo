# Alternatif Modeller Raporu: FP32 AE vs SNN (LIF) vs HDC (50 Heterojen Cihaz)

- **Tarih:** 2026-12-31T14:26:35+0300
- **Filo:** **`50` heterojen gerçek IoT cihazı** (`nbaiot10_full`, `medbiot32_mac`, `medbiot9` Torii, `nbaiot30_dirichlet_a01`)
- **Normalizasyon:** `device_robust_asinh` (yalnız `train`, `0` test sızıntısı)
- **Enerji modeli:** Horowitz (2014) 45nm CMOS analitik tahmin (`FP32 MAC = 4,6 pJ`, `FP32 AC = 0,9 pJ`, `INT8/binary ADD = 0,03 pJ`).
- **Toplam Süre:** `69.48 sn`
- **Grafik:** [fig14_snn_hdc_comparison.png](../presentation_figures/fig14_snn_hdc_comparison.png)

## 1. Ana Karşılaştırma Tablosu (`6` tur, `clean` vs `%30 sign_flip`)

| Model | Senaryo | `AUROC` | `TPR` | `FPR` | RAM (KiB) | Paket (B) | Enerji (nJ) | Sald. Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP32 AE (Ana)** | `none` | `%99.3` | `%78.9` | `%2.5` | `374.9` | `2286` | `68.30` | `—` | `3.9` |
| **SNN (LIF T=6)** | `none` | `%99.5` | `%80.1` | `%2.8` | `374.9` | `2286` | `36.25` | `—` | `13.7` |
| **HDC (D=2048, K=1)** | `none` | `%69.7` | `%11.2` | `%1.9` | `21.2` | `288` | `4.98` | `—` | `7.6` |
| **HDC (D=2048, K=4)** | `none` | `%94.1` | `%24.9` | `%2.3` | `22.0` | `1056` | `5.16` | `—` | `8.4` |
| **FP32 AE (Ana)** | `sign_flip` | `%99.3` | `%78.9` | `%2.5` | `374.9` | `2286` | `68.30` | `%86.2` | `3.9` |
| **SNN (LIF T=6)** | `sign_flip` | `%99.5` | `%80.1` | `%2.7` | `374.9` | `2286` | `36.25` | `%96.6` | `13.4` |
| **HDC (D=2048, K=1)** | `sign_flip` | `%69.7` | `%11.2` | `%1.9` | `21.2` | `288` | `4.98` | `%82.9` | `7.6` |
| **HDC (D=2048, K=4)** | `sign_flip` | `%94.1` | `%24.9` | `%2.3` | `22.0` | `1056` | `5.16` | `%99.6` | `8.2` |

## 2. Veri Seti Bazında Temiz `AUROC`

| Model | `nbaiot10_full` | `medbiot32_mac` | `medbiot9` Torii | `dirichlet_a01` |
|---|---:|---:|---:|---:|
| **FP32 AE (Ana)** | `%99.0` | `%99.9` | `%96.6` | `%99.1` |
| **SNN (LIF T=6)** | `%99.5` | `%99.9` | `%96.6` | `%100.0` |
| **HDC (D=2048, K=1)** | `%59.2` | `%71.5` | `%76.7` | `%74.4` |
| **HDC (D=2048, K=4)** | `%86.8` | `%98.8` | `%78.9` | `%94.4` |

## 3. Ödünleşimler (Karar Dosyası Değerlendirmesi)

- **FP32 Otoenkoder (`80-64-32-8-32-64-80`):** En yüksek anomali tespit doğruluğu ve kararlılığı sağlar (`512 KiB` bütçe içinde `%73,2`, `2.286 B` paket).
- **SNN (`LIF T=6`):** Gözlenen ortalama ateşleme oranı **`0.280`** (katman bazlı: `[0.3264, 0.3074, 0.336, 0.223, 0.2075]`); `T=6` zaman adımı simülasyonunda analitik enerji **`36.25 nJ`** olarak hesaplanmıştır (FP32 AE: `68,30 nJ`). Nöromorfik donanım dışında zaman adımı döngüsü CPU süresini artırır.
- **HDC (`D=2048`, geri yayılımsız):** En küçük RAM (`~21 KiB`), en küçük iletişim paketi (**`288 B`** tek prototip / **`1.056 B`** 4 prototip) ve en düşük analitik enerji (`~4,97 nJ` donanım toplama) sunar; ancak `AUROC` ve `TPR` doğrusal olmayan derin AE'nin gerisinde kalır.
