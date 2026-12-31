# Birleşik Dönem Sonu Entegrasyon Raporu (`bitirme-donem-sonu-demo`)

- **Tarih:** 31 Aralık 2026
- **Hedef:** 14 Ocak 2027 BM495/496 Jüri Sunumu
- **Kaynaklar (değiştirilmeden korundu):**
  - Zeynep: `fl-iot-50dev-docker` (`main` @ `31d35fa`)
  - Kerem: `bitirme-demo-kerem-main` (`device_core/` saf Python + SQLite çekirdeği)

---

## 1. Şema Sözleşmesi Birliği (`aligned_80_jit`)

| Alan | Değer |
|---|---|
| Aktif şema kimliği | `aligned_80_jit` |
| Sütun sayısı | `80` |
| `SHA-256` (sıralı sütun listesi) | `210354d0b70be223593708effc315a1f54a4119f78f9d7a13a252a7346b9d10a` |
| `aligned_80_h` durumu | **Açıkça reddedilir** (`verify_active_schema` `ValueError` fırlatır) |
| Varsayılan model profili | `zeynep_relu_adam_asinh` (`80-64-32-8-32-64-80`, `15.128` param, `60.512 B` FP32) |
| Alternatif desteklenen profil | `kerem_tanh_sgd_asinh` (`Tanh + SGD lr=0.03 + device_robust_asinh`) |

---

## 2. Çift Fazlı `Ledger` (512 KiB) Doğrulaması

Kerem'in `Ledger` sınıfı (`device_core/ledger.py`), **hem `training` hem `merge` fazlarında** eksiksiz kapatılarak (`covered=True`) birleştirildi:

| Kalem / Faz | Adam (`zeynep_relu_adam_asinh`) | SGD (`kerem_tanh_sgd_asinh`) |
|---|---|---|
| `training` fazı tepe | `380,21 KiB` (`389.336 B`) | `≤ 512 KiB` (`UYGUN`) |
| `merge` fazı tepe (90 KiB tampon dahil) | `390,21 KiB` (`399.576 B`) | `≤ 512 KiB` (`UYGUN`) |
| Bütçe sınırı | `512,00 KiB` (`524.288 B`) | `512,00 KiB` (`524.288 B`) |
| **Durum** | **`UYGUN`** | **`UYGUN`** |

> İlk önce Kerem'in ayrı demosunda `DOĞRULANAMADI` olarak kalan birleştirme (`merge`) fazı, birleşik `UnifiedIoTNode` içinde **gerçek `90 KiB` yeniden birleştirme tamponu + aday delta + doğrulama çalışma alanıyla** kapatıldı.

---

## 3. Gerçek Veri ile 11 Adımlı Jüri Prototipi Sonuçları

Komut:
```powershell
& 'D:\fliot_env\venv311\Scripts\python.exe' scripts/run_unified_demo.py --data-root D:/fliot_data/processed --n-devices 8 --out docs/demo_data/unified_11step.json
```

Kayıt dosyası: [docs/demo_data/unified_11step.json](demo_data/unified_11step.json)  
Çalışma modu: **`real_nbaiot_medbiot`** (`nbaiot10_full`, `medbiot32_mac`, `medbiot9` Torii — `8` heterojen cihaz, alıcı: `iot_00_nbai_Danmini_Doorbell`, saldırgan: `iot_43_medb_torii_light`)  
Toplam süre: **`0,484 sn`** · Sonuç: **`11/11 PASS`**

| Adım | Başlık | Durum | Öne Çıkan Gerçek Ölçüm |
|---|---|---|---|
| 1 | Sistem Başlatma & Şema Sözleşmesi | **PASS** | `aligned_80_jit` doğrulandı (`210354d0...`), `aligned_80_h` reddedildi |
| 2 | Normal Davranış Öğrenimi (Warmup `v0`) | **PASS** | Ort. train loss `0,27685`, ort. %99 eşik `0,39242`, `10.000` aktif ERK-like param |
| 3 | Yeni Trafik & Değişmez İlk Puan | **PASS** | `40` gerçek olay, **`AUROC = %100,0`**, **`TPR = %100,0`**, tekrar kaydı `duplicate=True` |
| 4 | Sürekli Öğrenme & Makbuz | **PASS** | `online v2` / `frozen v0`, tekrar `DUPLICATE`, çelişkili onay `VerdictConflict` engellendi, saldırı `NO_UPDATE` |
| 5 | Sıkıştırılmış Gossip & Çift Fazlı Ledger | **PASS** | **`2.286 B` (`26,471×`, `2` parça)**, tampon tepe `2.286 B`, `Ledger: UYGUN` (**`399.576 B ≤ 524.288 B`**) |
| 6 | Kötü Niyetli Enjeksiyon & Eski Sürüm Testi | **PASS** | `sign_flip` (`2.286 B`), **`stale_base_rejected = 1`** (single-writer koruması) |
| 7 | Byzantine Savunma Reddi | **PASS** | `cosine_reject`, `evidence = 0,15`, sürüm ve `SHA-256` değişmedi |
| 8 | Asimetrik Güven, Karantina & `k-of-n` Alarm | **PASS** | Tur `2` karantina (`[43]`), güven eğrisi **`0,187 → 0,1438 → 0,1143 → 0,094`**, `k=3` alarm onaylandı (`1` karantina + `1` TTL oyu düşürüldü) |
| 9 | Trafik Kesilince Bekleme Modu | **PASS** | `ACTIVE → WAITING`, sürüm (`v3`) ve karantina (`[43]`) korundu |
| 10 | Yeniden Başlatmadan Devam & Rollback | **PASS** | `WAITING → ACTIVE`, öğrenme (`v4`), rollback `v4 → hedef v0 → yeni v5`, **`chain_valid = True`** |
| 11 | Dashboard Telemetri & Zincir Özeti | **PASS** | `6` sürüm (`initial`, `learn×3`, `gossip_merge×1`, `rollback×1`), `82` kayıt, `5` makbuz |

---

## 4. Entegrasyon Sırasında Yakalanan Gerçek Güvenlik Açığı ve Çözümü

**Bulgu (`iot50/defense.py` → `quarantined_probe`):**
- İlk entegrasyon testinde, Tur 2'de `cosine_reject` ile karantinaya alınan (`trust = 0,187 < 0,22`) bir `sign_flip` saldırganının Tur 3'te `quarantined_probe` kapısından kendini affettirip karantinadan çıkabildiği (`0,187 → 0,254 → 0,316 → 0,372`) tespit edildi.
- Kök neden: `quarantined_probe` bloğu gevşek kosinüs yön kontrolünü (`loose_cosine_check`) atlıyor ve saldırı deltasını `mix_w = 0,10` ile küçülterek MSE ölçümüne sokuyordu; `norm = 1,40` olan ters yönlü delta `0,14` ölçeğinde yalnızca `+%0,17` kayıp artışı ürettiği için (`rel_tol = %5`) yüksek kanıt (`e > 0,9`) alıyordu.

**Düzeltme (yalnız bu birleşik repoda):**
- `iot50/defense.py` içinde `if cfg.use_trust and s in quar:` bloğuna `loose_cosine_check` eklendi. Ters yönlü güncelleme gönderen karantinadaki eş artık `quarantined_cosine_reject` (`evidence = 0,15`) ile reddediliyor ve karantinadan kendi başına kaçamıyor.
- Düzeltme sonrası güven eğrisi gerçek veride monotonik olarak **`0,250 → 0,187 → 0,1438 → 0,1143 → 0,094`** şeklinde düştü.

---

## 5. Test Özeti (`pytest`)

Komut:
```powershell
& 'D:\fliot_env\venv311\Scripts\python.exe' -m pytest -v tests/
```

Sonuç: **`45 passed in 11.14s`** (0 failed, 0 skipped):
- `30` test: `iot50/` (NumPy AE PyTorch eşliği, sıkıştırma, `90 KiB` tampon, `512 KiB` bütçe, savunma, trust/bandit/alarm, 50 cihaz manifest & Compose, gelişmiş senaryolar, P1 Docker mesh, model matrisi, `ResourceAwareScheduler`).
- `7` test: `tests/test_device_core_kerem.py` (Kerem'in `device_core` sözleşme, değişmez ilk puan, gecikmeli onay, çakışma, rollback, makbuz, `Ledger` testleri).
- `8` test: `tests/test_unified_11step.py` (`aligned_80_jit` kilidi ve `aligned_80_h` reddi, `NumPyAEAdapter` SQLite/rollback, çift fazlı `Ledger` 2 profil, single-writer stale reddi, 11 adımlı senaryo, dashboard `/api/unified-demo` HTTP uçları, `device_core`+`iot50`+`unified` AST RNG hijyeni).

> Orijinal `fl-iot-50dev-docker` ve `bitirme-demo-kerem-main` repolarına **hiçbir değişiklik yapılmamıştır**.
