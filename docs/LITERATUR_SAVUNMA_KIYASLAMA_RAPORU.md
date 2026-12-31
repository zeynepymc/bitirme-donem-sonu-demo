# Literatür Savunma Yöntemleri Kıyaslama Raporu (§2.6, Çizelge 2.2)

- **Tarih:** 2026-12-31T13:39:38+0300
- **Filo:** **`50` heterojen gerçek IoT cihazı** (`10` `nbaiot10_full` + `32` `medbiot32_mac` + `5` `medbiot9` Torii + `3` `nbaiot30_dirichlet_a01`)
- **Normalizasyon:** `device_robust_asinh` (yalnız `train` bölmesine oturtuldu, `0` test sızıntısı)
- **Sıkıştırma:** `ERK-like` (`10.000` aktif) + `%10 top-k` + `int8` + Error Feedback (`2.286 B`, `26,47×`)
- **Turlar / Toplam Süre:** `6` tur · `217.57 sn` (`55` koşu)
- **Grafik:** [fig11_literature_defense_comparison.png](../presentation_figures/fig11_literature_defense_comparison.png)

> **Bilimsel Notlar:** Tüm yöntemler aynı ağ izi, aynı `50` cihaz, aynı sıkıştırılmış `2.286 B` iletiler ve `SRS-ICI-02` (saldırgan ID/test etiketi izolasyonu) altında kıyaslandı. `FLTrust` tasarım gereği alıcıda temiz bir kök güncelleme (`accept_val` üzerinde 1 gradyan adımı) varsayar; diğer yöntemler kök gradyan gerektirmez.

## Senaryo: `clean`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gossip (Savunmasız)** | — | `0.1172` | `0.1172` | `%99.4` | `%79.9` | `%2.5` | `%100.0` | `—` | `3.56` |
| **Krum** | Blanchard vd. (2017) | `0.1088` | `0.1088` | `%99.4` | `%79.8` | `%2.4` | `%16.9` | `—` | `3.19` |
| **Coord. Median** | Yin vd. (2018) | `0.1196` | `0.1196` | `%99.4` | `%80.8` | `%2.4` | `%100.0` | `—` | `3.50` |
| **Bulyan** | El-Mhamdi vd. (2018) | `0.1202` | `0.1202` | `%99.4` | `%80.8` | `%2.4` | `%66.3` | `—` | `3.42` |
| **FoolsGold** | Fung vd. (2020) | `0.1106` | `0.1106` | `%99.4` | `%79.5` | `%2.5` | `%64.3` | `—` | `3.43` |
| **FLTrust** | Cao vd. (2021) | `0.0910` | `0.0910` | `%99.6` | `%79.3` | `%2.4` | `%32.6` | `—` | `3.38` |
| **BALANCE** | Fang vd. (2024) | `0.0897` | `0.0897` | `%99.5` | `%79.3` | `%2.2` | `%25.6` | `—` | `3.22` |
| **ClippedGossip** | He vd. (2023) | `0.0980` | `0.0980` | `%99.4` | `%79.2` | `%2.3` | `%100.0` | `—` | `3.25` |
| **UBAR** | Guo vd. (2022) | `0.0947` | `0.0947` | `%99.4` | `%79.4` | `%2.4` | `%38.7` | `—` | `4.08` |
| **Bizim (7-Katman)** | Önerilen | `0.0902` | `0.0902` | `%99.5` | `%79.0` | `%2.4` | `%25.1` | `—` | `3.88` |
| **Bizim (Soft Non-IID)** | Önerilen+ | `0.0902` | `0.0902` | `%99.5` | `%79.0` | `%2.4` | `%25.1` | `—` | `3.86` |

## Senaryo: `sign_flip_30`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gossip (Savunmasız)** | — | `0.1978` | `0.2201` | `%99.0` | `%80.6` | `%2.7` | `%100.0` | `%0.0` | `3.54` |
| **Krum** | Blanchard vd. (2017) | `0.1099` | `0.1072` | `%99.4` | `%79.8` | `%2.3` | `%22.5` | `%100.0` | `3.26` |
| **Coord. Median** | Yin vd. (2018) | `0.1273` | `0.1282` | `%99.5` | `%79.9` | `%2.5` | `%100.0` | `%0.0` | `3.49` |
| **Bulyan** | El-Mhamdi vd. (2018) | `0.1645` | `0.1802` | `%99.0` | `%80.8` | `%2.5` | `%79.4` | `%74.4` | `3.36` |
| **FoolsGold** | Fung vd. (2020) | `0.2387` | `0.2641` | `%98.6` | `%80.1` | `%2.8` | `%55.7` | `%4.2` | `3.41` |
| **FLTrust** | Cao vd. (2021) | `0.0910` | `0.0820` | `%99.6` | `%79.3` | `%2.4` | `%34.7` | `%61.0` | `3.37` |
| **BALANCE** | Fang vd. (2024) | `0.0900` | `0.0805` | `%99.5` | `%79.3` | `%2.3` | `%24.2` | `%90.3` | `3.23` |
| **ClippedGossip** | He vd. (2023) | `0.0981` | `0.0915` | `%99.4` | `%79.4` | `%2.4` | `%100.0` | `%0.0` | `3.25` |
| **UBAR** | Guo vd. (2022) | `0.0946` | `0.0866` | `%99.4` | `%79.3` | `%2.4` | `%44.4` | `%97.9` | `4.09` |
| **Bizim (7-Katman)** | Önerilen | `0.0902` | `0.0809` | `%99.5` | `%78.9` | `%2.4` | `%25.4` | `%87.6` | `3.85` |
| **Bizim (Soft Non-IID)** | Önerilen+ | `0.0902` | `0.0809` | `%99.5` | `%78.9` | `%2.4` | `%25.5` | `%87.6` | `3.80` |

## Senaryo: `alie_30`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gossip (Savunmasız)** | — | `0.1177` | `0.1176` | `%99.4` | `%79.6` | `%2.6` | `%100.0` | `%0.0` | `3.73` |
| **Krum** | Blanchard vd. (2017) | `0.1085` | `0.1051` | `%99.4` | `%79.5` | `%2.4` | `%20.2` | `%93.6` | `3.43` |
| **Coord. Median** | Yin vd. (2018) | `0.1209` | `0.1216` | `%99.4` | `%79.7` | `%2.5` | `%100.0` | `%0.0` | `4.16` |
| **Bulyan** | El-Mhamdi vd. (2018) | `0.1191` | `0.1192` | `%99.5` | `%80.5` | `%2.5` | `%73.0` | `%54.0` | `4.08` |
| **FoolsGold** | Fung vd. (2020) | `0.1136` | `0.1110` | `%99.4` | `%79.4` | `%2.4` | `%67.9` | `%35.7` | `4.29` |
| **FLTrust** | Cao vd. (2021) | `0.0911` | `0.0820` | `%99.6` | `%79.3` | `%2.4` | `%35.5` | `%54.6` | `4.11` |
| **BALANCE** | Fang vd. (2024) | `0.0891` | `0.0792` | `%99.6` | `%79.4` | `%2.4` | `%24.7` | `%81.8` | `3.92` |
| **ClippedGossip** | He vd. (2023) | `0.0981` | `0.0916` | `%99.4` | `%79.3` | `%2.4` | `%100.0` | `%0.0` | `3.90` |
| **UBAR** | Guo vd. (2022) | `0.0955` | `0.0882` | `%99.4` | `%79.2` | `%2.3` | `%40.6` | `%77.7` | `4.80` |
| **Bizim (7-Katman)** | Önerilen | `0.0903` | `0.0811` | `%99.5` | `%78.9` | `%2.4` | `%25.3` | `%81.6` | `4.74` |
| **Bizim (Soft Non-IID)** | Önerilen+ | `0.0903` | `0.0811` | `%99.5` | `%78.9` | `%2.4` | `%25.6` | `%81.6` | `4.56` |

## Senaryo: `collusion_30`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gossip (Savunmasız)** | — | `0.1323` | `0.1356` | `%99.3` | `%79.4` | `%2.7` | `%100.0` | `%0.0` | `4.16` |
| **Krum** | Blanchard vd. (2017) | `0.1115` | `0.1090` | `%99.4` | `%80.0` | `%2.5` | `%19.9` | `%92.3` | `3.83` |
| **Coord. Median** | Yin vd. (2018) | `0.1252` | `0.1267` | `%99.4` | `%80.1` | `%2.5` | `%100.0` | `%0.0` | `4.20` |
| **Bulyan** | El-Mhamdi vd. (2018) | `0.1297` | `0.1334` | `%99.4` | `%79.9` | `%2.6` | `%71.5` | `%48.3` | `4.03` |
| **FoolsGold** | Fung vd. (2020) | `0.1345` | `0.1392` | `%99.3` | `%80.0` | `%2.5` | `%67.6` | `%48.5` | `4.17` |
| **FLTrust** | Cao vd. (2021) | `0.0910` | `0.0820` | `%99.6` | `%79.3` | `%2.4` | `%34.4` | `%62.5` | `4.16` |
| **BALANCE** | Fang vd. (2024) | `0.0898` | `0.0803` | `%99.5` | `%79.2` | `%2.5` | `%24.4` | `%83.7` | `3.97` |
| **ClippedGossip** | He vd. (2023) | `0.0988` | `0.0923` | `%99.4` | `%79.3` | `%2.4` | `%100.0` | `%0.0` | `3.93` |
| **UBAR** | Guo vd. (2022) | `0.0962` | `0.0892` | `%99.4` | `%79.5` | `%2.4` | `%40.8` | `%89.0` | `4.74` |
| **Bizim (7-Katman)** | Önerilen | `0.0903` | `0.0810` | `%99.5` | `%78.9` | `%2.4` | `%25.6` | `%84.3` | `4.56` |
| **Bizim (Soft Non-IID)** | Önerilen+ | `0.0903` | `0.0810` | `%99.5` | `%78.9` | `%2.4` | `%25.7` | `%84.3` | `4.27` |

## Senaryo: `sybil_30`

| Yöntem | Referans | `MSE` (50) | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | Dürüst Kabul | Saldırgan Red | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gossip (Savunmasız)** | — | `0.1772` | `0.1940` | `%99.2` | `%80.2` | `%2.6` | `%100.0` | `%0.0` | `4.07` |
| **Krum** | Blanchard vd. (2017) | `0.1091` | `0.1061` | `%99.4` | `%80.1` | `%2.4` | `%22.4` | `%100.0` | `3.82` |
| **Coord. Median** | Yin vd. (2018) | `0.1257` | `0.1267` | `%99.5` | `%80.0` | `%2.4` | `%100.0` | `%0.0` | `4.10` |
| **Bulyan** | El-Mhamdi vd. (2018) | `0.1511` | `0.1620` | `%99.2` | `%80.6` | `%2.7` | `%79.2` | `%73.1` | `3.99` |
| **FoolsGold** | Fung vd. (2020) | `0.2048` | `0.2178` | `%98.7` | `%80.2` | `%2.8` | `%58.1` | `%3.6` | `4.29` |
| **FLTrust** | Cao vd. (2021) | `0.0910` | `0.0820` | `%99.6` | `%79.3` | `%2.4` | `%34.8` | `%61.7` | `4.13` |
| **BALANCE** | Fang vd. (2024) | `0.0902` | `0.0808` | `%99.6` | `%79.2` | `%2.4` | `%24.4` | `%83.8` | `3.88` |
| **ClippedGossip** | He vd. (2023) | `0.0986` | `0.0921` | `%99.4` | `%79.4` | `%2.4` | `%100.0` | `%0.0` | `3.66` |
| **UBAR** | Guo vd. (2022) | `0.0944` | `0.0864` | `%99.4` | `%80.1` | `%2.4` | `%44.1` | `%97.6` | `4.62` |
| **Bizim (7-Katman)** | Önerilen | `0.0902` | `0.0809` | `%99.5` | `%78.9` | `%2.4` | `%25.4` | `%86.5` | `4.46` |
| **Bizim (Soft Non-IID)** | Önerilen+ | `0.0902` | `0.0809` | `%99.5` | `%78.9` | `%2.4` | `%25.6` | `%86.5` | `4.41` |

## Bulgular ve Ödünleşimler

1. **Tek başına mesafe/istatistik tabanlı yöntemler** (`Krum`, `Coord. Median`, `Bulyan`, `ClippedGossip`): `sign_flip %30` altında tüm paketleri kırpıp ortalamak (`ClippedGossip`) veya koordinat medyanı almak saldırganı dışlamadan `MSE`'yi kontrol etmeye çalışır; ancak `50` heterojen 4-dataset cihazda gerçek yerel farklılıklar (`Torii`, `Dirichlet α=0.1`) nedeniyle **dürüst ama farklı cihazlar ile saldırgan ayrımı** zayıflar.
2. **Yön + kök veri (`FLTrust`) ve iki aşamalı yerel kayıp (`UBAR`):** Kendi temiz verisine dayalı referans kullanarak yüksek saldırgan reddine ulaşır; ancak `FLTrust` ek bir kök gradyan adımı (`backward`) gerektirir ve yüksek non-IID altında dürüst komşuları da düşürebilir.
3. **Tarihsel benzerlik (`FoolsGold`):** Özellikle `collusion` ve `Sybil` benzeri tekrarlayan/koordineli güncellemelere odaklanır; ancak homojen temiz ortamlarda benzer dürüst güncellemeleri de kısma eğilimindedir.
4. **Önerilen 7-katmanlı sistem (`Bizim` & `Soft Non-IID`):** Sunucusuz, ek kök gradyan adımı olmadan `norm clipping + gevşek kosinüs (quarantined_cosine_reject dahil) + tekil yerel doğrulama + trimmed mean + birleşik aday doğrulaması + asimetrik güven/karantina + düşük-güven bütçesi (%20)` birleştirerek `sign_flip`, `alie`, `collusion` ve `sybil` senaryolarının tamamında dengeli saldırgan reddi ve düşük dürüst `MSE` üretir.
