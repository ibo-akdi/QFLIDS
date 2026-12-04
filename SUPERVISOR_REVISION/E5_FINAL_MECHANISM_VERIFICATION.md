# E5 Final Mechanism Verification

## Karar

**PASS — gerçek client-update clipping ve Gaussian perturbation yolu izole bir denetim koşusunda doğrulandı.** Denetim yalnızca Seed 42 / `eps_0.5` koşusunu, yeni ve ayrılmış supervisor output'unda çalıştırdı; tamamlanmış E1–E6 sonuçları değiştirilmedi.

## Koşu ve kayıtlar

- Durum: `COMPLETED`; selected round: 3.
- Run: `results/supervisor_revision/e5_mechanism_audit/seed42_eps_0.5_attempt01/`
- Manifest: aynı dizindeki `run_manifest.json`; config SHA-256 `e222620276406a5dd8984b45c8e382d7828b19deb33a2d5cb7a32e71ee175e7f`.
- DPAPI ile şifrelenmiş telemetri: `results/supervisor_revision/e5_private_mechanism_audit/seed42_eps_0.5_attempt01/telemetry.dpapi`; ciphertext SHA-256 `d5c1887ab4b31787218a052a21265a98b9accdb7f1a397e07fbe7954a32166f8`.
- Checkpoint SHA-256 `9271127029a7c2e701f55a6dd29375711a99d549b54ba515eac40e49bc56a088`; selected ve final test state hash öneki `ca4dab58eb77` eşleşti.
- Süre: 29.44 saniye.

Telemetri değerlerinin kendileri hassas olabileceğinden bu raporda norm, clipping oranı/ölçeği veya gerçekleşen gürültü normu sayıları yayımlanmamıştır. Şifreli içerik yalnızca kısıtlı denetim alanında saklandı; genel `results.json`, manifest ve config snapshot içine norm listeleri, güncelleme/noise vektörleri veya RNG state yazılmadı.

## Mekanizma ve gerçek akış

Dondurulmuş ayarlar korunmuştur: `C=1`, hedef toplam `ε=0.5`, `δ=1e-5`, beş round, round başına hedef `ε=0.1`, `δ=2e-6`, sensitivity üst sınırı `2C=2`, analytic Gaussian kalibratöründen `σ=69.3889211455`, secure OS-backed RNG, sampling amplification yok. Manifest formal end-to-end DP garantisi olmadığını ve bunun update-perturbation muhasebesi olduğunu açıkça kaydeder.

Gerçek koşuda üç istemcinin beş round güncellemeleri için 15 round-update gözlemi üretildi. Korunan telemetri; clipping değerlendirmesi/aktivasyonu, clipping öncesi-sonrası normların toplulaştırılmış özeti, sigma, gerçekleşen noise normlarının toplulaştırılmış özeti ve işlem sırasını kapsıyor. İnceleme, yerel SGD → birleşik katsayı/bias deltası → ortak L2 clipping → Gaussian ekleme → uniform aggregation sırasının kullanıldığını doğruladı. Gürültü aggregation öncesinde eklenmiştir. Client kimlikli hassas normlar genel dosyalara yazılmadı.

## Veri ve model provenance

- Clean manifest SHA-256: `974ea39c0640e9700eb15677a4fee2625258ff5231ee4fb7e5b47ef5c129db0f`.
- Train / validation / test NPZ SHA-256: `3b6adc3338258001fb06beb9bfbae319d4cc04097de3b711a0b4977dcfe6bacb` / `d1518519627f0ed22aad28ce6b5204510ef0184b718bf89e212fc4ea49d18f44` / `3c3b39575b187d05f4c3249c6898d3c0565f3062651091f50fda45739545db92`.
- E1 preprocessing SHA-256: `eeb9e61955c470e70157e6cb5c5920f3bbefe00c56da22c2f344e2fc2f4d1644`.
- E3 alpha-1 partition fingerprint: `b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3`.
- Test verisi checkpoint seçimine katılmadı; legacy cache kullanılmadı.

## Gizli kayıt güvenliği ve testler

Windows DPAPI CurrentUser ile şifreleme, korumalı DACL (current user ve SYSTEM) ve şifre çözme round-trip'i doğrulandı. Erişim kısıtlı dizin gerçek hedef konumunda denetlendi. Kamuya açık çalışma çıktılarında hassas norm/noise/RNG verisi bulunmadı; telemetry plaintext diske yazılmadı. Kod değişiklikleri varsayılan kapalıdır ve audit telemetry yalnızca açık `--mechanism-audit` seçeneği ile, yalnız allowlist edilmiş Seed 42 `eps_0.5` supervisor yolu için etkinleşir.

Odaklı supervisor closure testleri: **9 passed**. Tüm regresyon: **396 passed, 2 warning**. İki warning mevcut sklearn `y_pred contains classes not in y_true` uyarılarıdır; testler ilgili tahmin-only sınıf davranışını sınar.

## Bilimsel sınırlar

Bu kayıt update-level clipping/noise akışının gerçek yürütme kanıtıdır; formal record-level veya end-to-end DP, DP-SGD, secure aggregation ya da gerçek dağıtık istemci izolasyonu kanıtı değildir. İstatistiklerin gizli kalması nedeniyle bu rapor sayısal clipping etkinlik oranı veya noise normu açıklamaz. Epsilon muhasebesi yalnız tanımlı sabit-client update transcript / replacement adjacency ve basic composition varsayımları içinde raporlanmalıdır.
