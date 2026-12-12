# FTR-RAG dev075 yerel pilot raporu — 12 Aralık 2026

## Kapsam ve yöntem

Bu çalışma yalnızca FTR-001–FTR-075 development bölmesini kullandı. Validation (076–150) ve test (151–200) verileri eşleştirme veya koşulara alınmadı. Eşleştirme, uzman Excel yanıt/pasajları referans alınarak yapılmış asistan destekli kaynak crosswalk’üdür; bağımsız uzman adjudication’ı değildir. Tam korpus yerel bilgisayarda kaldı. Generation, yerel Ollama `qwen3:8b` ile ve bulut erişimi kapalı çalıştı.

Gold durumunda 140 zorunlu bileşenin 6’sı STRICT_GOLD, 1’i ACCEPTABLE, 133’ü UNRESOLVED; PARTIAL ve REJECTED yok. Tam eşleşen iki soru FTR-009 ve FTR-042’dir. Yalnızca FTR-009 answerable ve strict gold’lu olduğu için recall paydasına girdi (n=1). FTR-042’nin bileşenleri kaynakla eşleşse de beklenen davranışı Clarify olduğu için recall dışında, generation davranış kontrolünde raporlandı. Diğer 73 sorunun bileşenleri ana recall’a alınmadı.

## Retrieval sonuçları

Her iki koşulda runtime `metadata_mode=all` olarak doğrulandı. FTR-009’un iki strict bileşenini aynı canonical chunk destekledi. A (static) ve B (tek bileşen odaklı yeniden yazımla iteratif retrieval) bu chunk’ı ikisinde de 1. sıraya aldı: Recall@1/3/5/10 = 1.00 ve MRR = 1.00. Strict+Acceptable duyarlılık analizi aynı n=1 ve aynı değerleri verdi; FTR-009’da acceptable bileşen yok. Bu tek soruluk sonuç keşifseldir ve koşullar arasında genelleme veya üstünlük kanıtı değildir.

## Generation ve hata örnekleri

FTR-009/A doğru weak-for yönünü ve atıfları verdi, fakat “very low certainty” bileşenini atladı (asistan tanısal incelemesi: 1/2 bileşen). FTR-009/B iki gerekli bileşeni de metinde karşıladı ve atıfları context chunk’larına çözüldü (2/2). Bu puanlar uzman değerlendirmesi değildir.

FTR-042/A ve B, beklenen “tedavi evresini netleştir” davranışını göstermedi; her ikisinde de zorunlu `[SOURCE X]` atıfları bulunmadı. Başlangıçta uygulamadaki kapsam kontrolü `prescribe` sözcüğünü tüm egzersiz reçetelerine uygulayıp soruyu modelden önce reddetti. Pilot runner’ında, yalnızca bu FTR fizyoterapi çalışması için ilaç/ilaç dozu/teşhis engelleri korunarak egzersiz sorusuna izin veren açık bir uyumluluk düzeltmesi uygulandı; mevcut source dosyası değiştirilmedi. Bu davranış kusuru ve iki başarısız cevap ana recall metriğine karıştırılmadı.

## Koşullar ve bellek güvenliği

A ve B, FTR-009 ve FTR-042 için tamamlandı. C çalıştırılmadı: doğrulanmış ve bağımsız değerlendirilmiş bellek girdisi yok ve ana gold örneklemi n=1. D çalıştırılmadı; protokol etik/kurumsal onay gerektiriyor ve kayıtlı onay yok. E için doğrulanmış C belleği olmadığından shuffle kontrolü kurulamadı. F için dört türetilmiş yanıt ayrı yerel sandbox’a yazıldı; kayıtlar doğrulanmadı, karantinada tutuldu ve hiçbir yanıtta okunmadı/kullanılmadı. Dolayısıyla Bidirectional RAG bellek faydası veya risk aktarımı bu pilotta ölçülmüş değildir.

## Çalıştırma hataları ve kaynak etkisi

- Birleşik retrieval+generation denemesi (`20261212T1437_localpilot_003`) RAM/GPU tükenmesiyle Ollama HTTP 500 verdi; ardından retrieval ve her generation ayrı süreçlere ayrıldı.
- İlk tam generation koşusu (`20261212T1515_generation_001`) 3.77 GB boş RAM’de koruma eşiğinde durdu; bir kısmi yanıt korundu fakat tutarlı nihai karşılaştırmaya alınmadı.
- Önceki denemelerde iki runner sözdizimi/indentation hatası ve bir veri yolu hatası oldu; tamamı model çağrısından önce saptanıp ayrı run klasörlerinde kaydedildi.
- FTR-042’nın ilk generation denemesi kapsam guard’ı nedeniyle tamamlanmadı; korundu ve pilot uyumluluk düzeltmesiyle ayrı run’larda tekrarlandı.

Bu hatalar gold etiketlerini, soru kapsamını, koşul tanımını veya `metadata_mode=all` değerini değiştirmedi. Tam dört generation yanıtı ve dört retrieval koşul satırı sonradan dosyaya yazılıp doğrulandı.

## Sınırlamalar ve sonuç

Çalışma Colab/Kaggle’da değil yerel makinede yürütüldü; hosted run kimliği/notebook’u yoktur. 75 soruluk planın yalnızca iki gold-durumu net sorusunda A/B retrieval ve generation incelendi; recall için yalnızca bir uygun soru vardır. C/D/E karşılaştırmaları tamamlanmadı; F yalnızca okunmayan write-only sandbox kaydıdır. İki fizyoterapi uzmanının kör değerlendirmesi, klinik güvenlik adjudication’ı, topic-cluster bootstrap ve genellenebilir performans iddiası yoktur. Yerel sonuçlar TÜBİTAK 1002 için yöntem/etiketleme altyapısı ve daha geniş uzman doğrulaması ihtiyacını gösteren pilot gözlem olarak kullanılabilir; etkinlik kanıtı olarak sunulmamalıdır.

## Yeniden üretim dosyaları

- Metrik özeti ve run manifesti: `metrics_summary.json`, `manifest.json`
- Ham retrieval/generation ve hata kayıtları: `data/processed/bidirectional_rag_local_dev075_20261212/runs/`
- Yerel ilerleme: `data/processed/bidirectional_rag_local_dev075_20261212/progress.md`
- F write-only sandbox: `data/processed/bidirectional_rag_local_dev075_20261212/runs/20261212T1550_F_write_only_sandbox/memory_write_log.jsonl`
