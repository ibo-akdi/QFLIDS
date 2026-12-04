# QFL_IDS - Nihai Veri Butunlugu ve Leakage Denetimi

**Denetim tarihi:** 28 Ekim 2026  
**Kapsam:** CICIoT2023 kaynak train/validation/test CSV dosyalari; erisilebilir ornek arsivleri; E1-E9 ve extended validation veri referanslari; loader kontrolu.  
**Yapilmayanlar:** Model egitimi veya deney tekrari, kaynak kodu degisikligi, eski sonuc ya da makale degisikligi.

## 1. Yonetici ozeti

Uc kaynak CSV bulundu ve parca parca tarandi. Sutun sirasi korunarak 46 ozellik ve etiket birlikte karsilastirildiginda train-validation arasinda **57.744**, train-test arasinda **57.847**, validation-test arasinda **12.422 farkli ozellik vektoru** tam eslesti. Bu eslesmelerin hepsinde etiket de ayniydi; ayni ozellik vektorunun farkli etiketle eslestigi kayit bulunmadi. Bu, split dosyalarinin icerik bakimindan ayrik olmadigini dogrular. Fiziksel ag olayi kimligini kanitlamaz.

Arsivlenmis 600/1.000/5.000 ornek splitlerinde seed 42 icin train-validation 1 ve validation-test 1; seed 123 icin train-test 2 ve validation-test 2 tam icerik eslesmesi vardir. Seed 2026'da splitler arasi eslesme yoktur; uc seed'in testlerinde sirasiyla 3, 5 ve 5 tekrar satiri fazlasi bulunur. E1 dogal dagilim icin ham 46 ozellikli arsiv bulunamadi; yalnizca 4 boyutlu donusturulmus veri oldugundan ham satir butunlugu **NOT_VERIFIED**'dir.

**Nihai karar:** Icerik duzeyindeki split cakismalari dogrulandi. Ayni fiziksel olaylarin farkli splitlere dustugu ise kalici event/flow ID bulunmadigindan dogrulanamadi. Cakismalarin tum E1-E9 metriklerine etkisi hesaplanamiyor. Bu sonuclar olay duzeyinde bagimsiz test performansi olarak sunulamaz. Etkilenen protokoller temiz splitlerle yeniden dogrulanmadan nihai akademik teslim icin **bloklayici veri butunlugu belirsizligi** vardir.

## 2. Kaynak CSV dogrulamasi

Kaynaklar `../CICIOT23/train/train.csv`, `../CICIOT23/validation/validation.csv` ve `../CICIOT23/test/test.csv` konumlarinda bulundu. Satir sayilari sirasiyla 5.491.971, 1.176.851 ve 1.176.851; her dosyada 46 ozellik ve `label` sutunu var. SHA-256, sinif destekleri ve tarama ayrintilari `results/extended_validation/data_integrity_final/source_csv_overlap.json` icindedir.

| Split cifti | Ortak farkli ozellik vektoru | Ozellik + etiket tam eslesmesi | Ayni ozellik, farkli etiket |
|---|---:|---:|---:|
| Train-validation | 57.744 | 57.744 | 0 |
| Train-test | 57.847 | 57.847 | 0 |
| Validation-test | 12.422 | 12.422 | 0 |

Sayi, split cifti arasinda ortak olan farkli tam icerik vektorlerini verir; tum satir carpimlarinin toplami degildir. Buyuk CSV'ler parca parca okundu. Hash'ler adaylari bulmak icin kullanildi; tum adaylar yeniden okunarak sutun sirali little-endian float64 baytlari ve NFC-normalize etiket uzerinden kesin esitlik ile dogrulandi. Signed zero normalize edildi; bu yaklasik/toleransli karsilastirma degildir. Adaylarda farkli payload/hash carpismasi ve ayni ozellik-farkli etiket eslesmesi yoktu. Ozelliklerde NaN/Inf ve bos etiket bulunmadi.

Kaynak dosyalarin kendi icindeki exact feature+label tekrar fazlasi: train **134.565**, validation **6.297**, test **6.384** satir. Bunlar tekrar icerikli satirlardir; ayni olay mi yoksa ayni ozellik ve etikete sahip ayri akislar mi oldugu bilinmiyor.

## 3. Deney bazli overlap matrisi

Tam makinece okunabilir matris `results/extended_validation/data_integrity_final/experiment_overlap_matrix.csv` dosyasindadir. Ornek arastirma ve kaynak arsiv kimlikleri `archived_split_audit_enriched.csv` icindedir. Ayniligi SHA/manifest kaynak bagiyla kesin olan arsivler tekrar tekrar taranmadi.

| Deney grubu | Seed | Train-Val | Train-Test | Val-Test | Test ici tekrar fazlasi | Denetim durumu |
|---|---:|---:|---:|---:|---:|---|
| E1 rare / E2-E4 arsivleri | 42 | 1 | 0 | 1 | 3 | Ham 46 ozellikli arsiv dogrulandi; eslesmeler BruteForce. |
| E2-E4 | 123 | 0 | 2 | 2 | 5 | Ham arsiv dogrulandi; train-test Web, val-test Recon. |
| E2-E4 | 2026 | 0 | 0 | 0 | 5 | Splitler arasi eslesme yok; test ici tekrar var. |
| E1 natural | 42 | NR | NR | NR | NR | Yalniz 4D encoded arsiv var; ham satirlar dogrulanamadi. |
| E5 multiseed | 42/123/2026 | referans | referans | referans | referans | E5 `results.json` split hashleri ve archived alpha=1 partition baglantisi iceriyor; E5 klasorunde ham split yok. Sayilar seed referans arsivinden alindi, E5 dizisinde yeniden hash edilmedi. |
| E6 multiseed | 42/123/2026 | 1/0/0 | 0/2/0 | 1/2/0 | 3/5/5 | Manifest seed basina E4 arsivini gosteriyor. |
| E7 multiseed | 42/123/2026 | 1/0/0 | 0/2/0 | 1/2/0 | 3/5/5 | Seed manifestleri E4 arsivine bagli. |
| E8 v2 referans, train=600 | 42/123/2026 | 1/0/0 | 0/2/0 | 1/2/0 | 3/5/5 | `data_identity_by_seed` E4 referans arsivini gosteriyor. |
| E8 v2 expanded train=1.200/2.400 | 42/123/2026 | taban cakismasi | taban cakismasi | taban cakismasi | taban tekrarlar | Ek satirlarin reference splitlerle cakismayacak sekilde filtrelendigi belirtiliyor; tum expanded ham diziler mevcut degil. Taban cakismalari devam ediyor. |
| E9 multiseed | 42/123/2026 | 1/0/0 | 0/2/0 | 1/2/0 | 3/5/5 | Manifestler E4 arsivini ve seed split hashlerini gosteriyor. |
| E8 eski seed-42 pilotu | 42 | 0 | 0 | 1 | 3 | Ayrica train orneklemi; onceki audit val row 483 / test row 4736 eslesmesini buldu (BruteForce). |
| Extended noise / aggregation robustness full-support | 42/123/2026 | 1 | 0 | 1 | 3 | Uc seed etiketi de ayni E1 seed-42 sample artifact'ini kullaniyor. Bunlar bagimsiz veri seed'leri degil. |
| Extended noise verified smoke subset | 42 | 1 | 0 | 0 | 0 | 600 train + 180 validation/test indeksleri E1 rare ham arsivine karsi denetlendi. |

E2-E4'te alpha veya aggregation yontemi degisimi ayni seed'in sabit splitini degistirmez. E6, E7, E8 v2 ve E9 manifestleri E4/E2 arsivlerini kaynak gosteriyor. E5'in baglantisi split hashleri ve archived partition bildirimine dayali; E5 ham split dosyasi olmadigindan ayri satir hash denetimi yapilamadi. E8 eski pilotu v2'den ayri tutuldu.

Extended noise ve aggregation robustness altindaki `three_seed_full_support` klasorlerinde 42/123/2026 run etiketleri ayni E1 seed42 data dosyasina baglanmis. Dolayisiyla o uc sonucun seed degisimi model/partition rastgeleligini degistirse bile veri ornekleri bagimsiz degildir. Ayni seed42 split cakismalari her uc etikette de gecerli. Homogeneous/heterogeneous noise smoke alt-orneginde secilen 180 validation ve 180 test indeksini arastirdim: validation'da train ile ortak bir satir var; bilinen validation-test eslesmesinin diger uyesi test alt-ornegine alinmamis; test icinde tekrar yok. Diger kucuk pilotlarin tam raw array'leri olmadigi yerde matris `NOT_VERIFIED` birakiyor. `privacy_reproducibility` altindaki synthetic smoke CICIoT split'i degildir.

Onceki E8 seed42 hassasiyet audit'i bilinen bir validation/test satir ciftini cikardiginda alti E8 pilot kosulunda validation secilen round degismedi; test Macro-F1 farki en fazla yaklasik 0.000071, Balanced Accuracy farki en fazla 0.000707 oldu. Bu yalnizca E8 eski pilotundaki tek cift icin gecerli, diger seed/deneylere genellenemez.

## 4. Cakismalarin kaynagi

- **Kaynak CSV:** Icerik cakismalari ham dosyalarda mevcut; scaler/PCA kaynakli degil.
- **Sampling:** Dosyalar ayri ayri ornekleniyor. Satir bazinda tekrarsiz sampling, tekrarli icerik satirlarini veya splitler arasi ayni icerigin secilmesini engellemiyor.
- **Preprocessing:** Eslestirme ham 46 ozelliklerde goruluyor; preprocessing bunu olusturmadi.
- **Runner:** Cakismayi runner'in olusturduguna dair kanit yok; ancak sampling oncesinde uc kaynak split'i kapsayan fail-closed kontrol yok.

Ayni 46 ozellik ve etiket esitligi ayni fiziksel network event demek degildir. Farkli ozellik gosterimleri de ayni olayi temsil edebilir. Kalici event/flow ID olmadigindan olay duzeyinde karar verilemez.

## 5. Loader kontrolu

`src/data_pipeline.py:819-852` icindeki `check_data_leakage`, sadece ozellik satirlarinin `x.tobytes()` degerini MD5'ler. Etiket, acik sutun semasi/sirasi ve dtype/shape hash'e katilmaz. `tolerance` parametresi tanimli ancak kullanilmiyor; kontrol exact byte esitlesmesidir.

`src/data_pipeline.py:1026-1031` kontrolu sampling sonrasinda cagrilir. Preprocessor train'de fit edilir ve donusturme cagirilir; fakat kontrole verilen `X_train`, `X_val`, `X_test` dizileri ham/olceklenmemis girdilerdir. Yani denetim sampling sonrasi, scaling/PCA oncesi ve raw feature duzeyindedir. Yalniz train-test ve train-validation ciftleri kontrol edilir; validation-test ve split ici tekrarlar kontrol edilmez. Cagri `strict_feature_match=False` kullandigindan eslesmede hata atip durmaz, uyari yazar ve `True` doner. Tum kaynak CSV'leri sampling oncesi taramaz.

Bu nedenle seed123'te train-test match olmasina ragmen pipeline devam eder; seed42 train-validation match'i yalniz uyaridir. Val-test ve kaynak CSV'lerin buyuk intersection'i mevcut loader kapsaminda degildir.

**Minimal duzeltme onerisi (uygulanmadi):** Kalici event/flow ID varsa sampling oncesi grup ayrikligi kontrol edilsin. ID yoksa canonical feature+label duplicate'leri tek bir split grubunda tutan acik icerik-bazli politika uygulansin ve olay bagimsizligi kaniti olmadigi yazilsin. Uc split cifti ile split ici duplicate'ler kontrol edilsin; strict mod eslesmede fail-closed olsun. Bu denetimde kod degistirilmedi.

## 6. Etkilenen deneyler ve metriklere olasi etki

Ham ornek arshivinden dogrudan dogrulananlar E1 rare seed42, E2/E3/E4 seed42-123-2026, E3 pilot seed42 ve E7 pilot seed42'dir. E6/E7/E8 v2/E9 bu seed arsivlerine manifestle baglidir. E5 manifest baglantisi vardir ancak ham split array'i saklanmadigi icin bagimsiz raw-row kontrolu yoktur. E1 natural raw sample NOT_VERIFIED'dir.

Seed123'te train-test icerik match'i, training'de gorulen satir iceriginin testte de bulunabilecegini; validation-test match'i test iceriginin checkpoint seciminde yer almis olabilecegini gosterir. Seed42'de train-validation ve validation-test eslesmesi vardir. Seed2026 referans arshivinde splitler arasi match yoktur; test ici duplicate'ler yine testteki bazi icerikleri birden fazla sayar. Bu risklerin tum metriklerdeki sayisal etkisi eldeki verilerle bilinmiyor.

Sonuc klasorlerinde E1-E9 icin satir-bazli tahmin dosyalari bulunamadi; confusion matrix'ler toplu sayimdir ve temiz satir altkumesindeki metrikleri hesaplamaya yetmez. E8 eski pilotu icin yukaridaki sinirli hassasiyet analizi istisnadir. Bu nedenle tum sonuclari post-hoc duzeltmek veya validation checkpoint secimini yeniden yapmak mumkun degil. Bu denetimde egitim/deney calistirilmadi.

## 7. Yeniden calistirma gereksinimi

Minimum dogrulama plani: (1) varsa kalici event ID ile group split; yoksa exact ham feature+label icerigini splitler arasinda tek splitte tutan, sinif desteklerini raporlayan bir icerik-gruplu ornekleme; (2) ayni temiz splitlerin tum model kollarinda kullanilmasi; (3) preprocessing ve landmark fit'inin yalniz train'de yapilmasi; (4) checkpoint/hiperparametre seciminin temiz validation'da tekrarlanmasi; (5) test metriklerinin temiz testte yeniden hesaplanmasi. Seed42 ve seed123 referanslarini kullanan ana karsilastirmalar yeniden dogrulanmali. Seed2026 icin test ici tekrarlar unique-content veya group-aware test protokolunde yeniden ele alinmali. E1 natural ham sample elde edilemiyorsa NOT_VERIFIED kalmali.

Eski metriklere bir duzeltme katsayisi uygulamak uygun degil. Yalniz tekrarli test satirini cikarmak validation/train etkisini gidermez ve test tanimini degistirir. Bu asamada yeniden deney baslatilmadi.

## 8. Onceki rapor ve makale aciklamalarina etki

`PRIVACY_REPRODUCIBILITY_VALIDATION.md` ve `FINAL_REQUIREMENTS_COMPLIANCE_REPORT.md` onceki inceleme sirasinda kaynak CSV'lerin workspace'te olmadigini yazmis. Bu denetimde CSV'ler ustteki `CICIOT23` klasorunde bulundu; onceki raporlarin o tarihteki erisim durumu, mevcut durum degil.

`PAPER/QFL_IDS_SUBMISSION_FINAL.md` bolum 3.2 (yaklasik satir 155) train-validation/train-test kontrollerinden ve event ID yoklugundan bahsediyor. Bolum 7.8 (yaklasik satir 949-951) korunmus artifact'te bir train-validation ve sifir train-test match bulundugunu yaziyor. Bu seed42 arsivi icin dogru; ancak seed123 ve kaynak CSV bulgularini kapsamiyor. Makale degistirilmedi. Bu bolumler yeni bulgulari, olay kimligi belirsizligini ve temiz splitlerde yeniden dogrulama gereksinimini yansitmali.

## 9. Olay duzeyinde NOT_VERIFIED kalan noktalar

- Kalici flow/event ID olmadigindan ayni satir ayni fiziksel olay mi bilinmiyor.
- Farkli/yuvarlanmis ozellik vektorlerinin ayni olay olup olmadigi olculemiyor.
- Kaynaktaki tekrarlar duplicate event mi yoksa ayri akislar mi bilinmiyor.
- E1 natural ham split ve her extended run'in tam ham array'i mevcut degil.
- E1-E9 icin satir hizali tum tahminler yok; genel metrik etkisi hesaplanamiyor.

## 10. Nihai karar

1. **Kaynak splitlerde birebir cakisma var mi?** Evet: 57.744 train-validation, 57.847 train-test, 12.422 validation-test farkli tam feature vektoru eslesti; etiketleri de ayni.
2. **Hangi deneyler etkileniyor?** Dogrudan veya manifestle ortak split arshivine bagli E1 rare, E2-E9 seed42/123 referans kosullari ve bu datayi kullanan extended validation kosullari. E1 natural ham ornek NOT_VERIFIED. Ana seed2026 arshivinde cross-split eslesme yok ancak test duplicate'i var. Extended noise/aggregation full-support kosullarinda seed etiketleri ayni seed42 satirlarini kullaniyor.
3. **Train-test overlap var mi?** Kaynak CSV'de var; sample seed123'te 2. Seed42/2026 sample arshivinde yok.
4. **Validation-test overlap var mi?** Kaynak CSV'de var; seed42 sample'inda 1, seed123'te 2.
5. **Loader neden yakalayamadi?** Sampling sonrasi yalniz train-val/train-test kontrolu; feature-only hash; val-test/split-ici ve kaynak-level audit yok; non-strict mod uyaridan sonra devam ediyor.
6. **Sonuclar tekrar hesaplanmali mi?** Etkilenen sonuclar temiz splitlerde yeniden degerlendirilmeden leakage-robust kabul edilemez. Tum metriklerin etkilenme miktari bilinmiyor. Eski sonuclar bu denetimde degistirilmedi.
7. **Teslimi engelleyen dogrulanmis sorun var mi?** Evet. Split icerik ayrikligi saglanmamis. Ayni fiziksel olay leakage'i kanitlanmis degil; ancak bagimsiz test ve sonuc guvenilirligi iddialarini engelleyen dogrulanmis bir blocker'dir. Makale bu kaniti yansitmali ve temel metrikler temiz splitte dogrulanmalidir.

## Kaynak artifact'leri

- Kaynak CSV tam taramasi: `results/extended_validation/data_integrity_final/source_csv_overlap.json`
- Kaynak split cifti ozeti: `results/extended_validation/data_integrity_final/source_split_overlap.csv`
- Kaynak ici tekrarlar: `results/extended_validation/data_integrity_final/source_within_split_duplicates.csv`
- Ornek archive denetimi: `results/extended_validation/data_integrity_final/archived_split_audit_enriched.csv`
- Deney/seed matrisi: `results/extended_validation/data_integrity_final/experiment_overlap_matrix.csv`
- Makine ozeti: `results/extended_validation/data_integrity_final/integrity_summary.json`
- Onceki E8 audit: `results/e8_integrity_reference_audit_20261021_v2/REPORT.md`, `duplicate_metric_sensitivity.json`
- Loader: `src/data_pipeline.py:819-852`, `1026-1031`
- Makale: `PAPER/QFL_IDS_SUBMISSION_FINAL.md` bolum 3.2 ve 7.8
