# Merkezi `FedAvg` / `FedMedian` & Sıfır-Gün `Mirai` / LOO Raporu (Saf NumPy)

- **Tarih:** 2026-12-31T14:34:51+0300
- **Bağımlılık:** Saf NumPy FP32 (PyTorch veya Flower zorunlu olmadan doğrudan bu repoda tekrar çalıştırılabilir).
- **Toplam Süre:** `31.16 sn`
- **Grafik:** [fig15_fed_baselines_and_zeroday.png](../presentation_figures/fig15_fed_baselines_and_zeroday.png)

## 1. Merkezi `FedAvg` & `FedMedian` vs Bizim Gossip (50 Heterojen Cihaz, 4 Veri Seti)

| Senaryo | Yöntem | Dürüst `MSE` | `AUROC` | `TPR` | `FPR` | İstemci/Tur İletişim | Sunucu Tepe RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | **FedAvg (Sunuculu)** | `0.2176` | `%97.9` | `%81.7` | `%2.4` | `75.64 KiB` | `1891.0 KiB` |
| `clean` | **FedMedian (Sunuculu)** | `0.2358` | `%97.9` | `%77.0` | `%2.5` | `75.64 KiB` | `1891.0 KiB` |
| `clean` | **Bizim Gossip (2.286 B)** | `0.1058` | `%99.3` | `%78.9` | `%2.5` | `13.39 KiB` | `0 (Sunucusuz)` |
| `sign_flip_30` | **FedAvg (Sunuculu)** | `9.4504` | `%92.8` | `%69.2` | `%2.0` | `75.64 KiB` | `1891.0 KiB` |
| `sign_flip_30` | **FedMedian (Sunuculu)** | `0.2724` | `%97.1` | `%80.7` | `%3.1` | `75.64 KiB` | `1891.0 KiB` |
| `sign_flip_30` | **Bizim Gossip (2.286 B)** | `0.1009` | `%99.1` | `%82.1` | `%3.4` | `13.39 KiB` | `0 (Sunucusuz)` |
| `alie_30` | **FedAvg (Sunuculu)** | `0.2667` | `%97.5` | `%81.5` | `%3.2` | `75.64 KiB` | `1891.0 KiB` |
| `alie_30` | **FedMedian (Sunuculu)** | `0.2753` | `%97.0` | `%80.8` | `%3.2` | `75.64 KiB` | `1891.0 KiB` |
| `alie_30` | **Bizim Gossip (2.286 B)** | `0.1018` | `%99.1` | `%82.1` | `%3.3` | `13.39 KiB` | `0 (Sunucusuz)` |

## 2. Sıfır-Gün `Mirai` Ailesi Holdout & LOO (`8` Cihaz, `40` Dosya)

- **Mirai içermeyen cihazlar (`undefined_no_mirai_in_dataset`, sıfır doldurulmadı):** `Ennio_Doorbell, Samsung_SNH_1011_N_Webcam`
- **Sınıflandırıcı başlık:** `8 → 32 → 1` (`321` param = `1.284 B`), yalnız `benign + Gafgyt` ile eğitildi (`0` Mirai satırı).

| AE Omurgası | Görülen Gafgyt CLF TPR / AUROC | **Sıfır-Gün Mirai CLF TPR / AUROC** | **Sıfır-Gün Mirai AE TPR / AUROC** |
|---|---:|---:|---:|
| **`local`** | `%82.6` / `%97.8` | `%46.9` / `%68.8` | **`%89.0` / `%99.8`** |
| **`fedavg`** | `%87.8` / `%94.4` | `%52.7` / `%71.3` | **`%89.0` / `%90.7`** |
| **`fedmedian`** | `%94.1` / `%96.7` | `%47.2` / `%68.2` | **`%88.8` / `%90.1`** |
| **`ours_gossip`** | `%87.8` / `%98.1` | `%48.2` / `%71.4` | **`%89.1` / `%99.8`** |

### Mirai Alt Türü Bazında Holdout & LOO (`ours_gossip` omurgası)

| Alt Tür | Holdout CLF TPR / AUROC | Holdout AE TPR / AUROC | LOO CLF TPR / AUROC | LOO AE TPR / AUROC |
|---|---:|---:|---:|---:|
| `mirai_ack` | `%28.1` / `%56.9` | **`%87.5` / `%100.0`** | `%66.0` / `%97.0` | **`%87.5` / `%100.0`** |
| `mirai_scan` | `%62.5` / `%92.6` | **`%87.2` / `%99.4`** | `%50.0` / `%96.6` | **`%87.2` / `%99.4`** |
| `mirai_syn` | `%85.0` / `%97.3` | **`%95.8` / `%99.7`** | `%81.7` / `%97.7` | **`%95.8` / `%99.7`** |
| `mirai_udp` | `%33.9` / `%58.7` | **`%87.5` / `%100.0`** | `%67.0` / `%95.5` | **`%87.5` / `%100.0`** |
| `mirai_udpplain` | `%31.9` / `%51.6` | **`%87.5` / `%100.0`** | `%64.1` / `%89.6` | **`%87.5` / `%100.0`** |
