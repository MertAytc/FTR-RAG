# FTR-001–FTR-075 Kev E3 yeniden sıralama deneyi

## Kapsam

Bu deney, her development sorusu için FTR-RAG’ın mevcut Dense + BM25 weighted RRF Top-20 adaylarını sabitler. Kev aynı 20 pasajı dört `score` ölçütüyle puanlar; yerel Python kodu E3 hesabını yapar ve adayları yeniden sıralar. Kev cevap metni üretmez, aday ekleyemez ve gold cevabı/etiketini görmez.

Çalışma, Jev pilotundaki reranking rolüne dayalı yeni bir uygulamadır; pilotun bire bir tekrarı değildir. Buradaki baseline, bu branch’teki gerçek RRF’dir. Jev raporundaki BGE+Jina baseline’ıyla aynı sayılmamalıdır. Opsiyonel BGE kolu bu ilk uygulamaya eklenmemiştir.

Google-hosted Colab’da bu FTR-001–FTR-075 pilotı için proje sahibi izni kaydedilmiştir. İzin yalnız bu çalışma kapsamındadır. Kaggle’a aktarma, kamuya açık dağıtım veya başka bir deney için izin değildir. Bu Colab çalışmasında soru ve pasajlar yalnız Colab runtime içindeki yerel Kev ve FTR-RAG süreçlerine gönderilir; harici LLM/API çağrısı yapılmaz.

## Sabit veri

- Soru split’i: `data/benchmarks/expert_150_20261211/splits/development_001_075.json`; FTR-001–FTR-075 sıralı 75 soru; SHA-256 `07aa83676e236d5cccb6f61d615e7f8c770c3bb0967c3bef034101847e3a9e72`.
- Corpus: `data/processed/chunks/`; 86 JSON dosyası, 13.894 benzersiz chunk, 219.015.193 bayt; birleşik SHA-256 `4eb569e5e1ea6ad40c00acf1794d740d0e039b4919a25c75e7bd36ec53731419`. Bu, protokolde anılan 13.895 chunk’lık workbook-metadata snapshot’ıyla aynı değildir.
- Her chunk dosyasının yolu ve hash’i `manifest.json` içinde bulunur. FTR-009’un primary-metric gold chunk ID’si `61d9683f478b91e26d738c7e`; mevcut corpus’ta doğrulanmıştır.
- V9 crosswalk: 140 bileşen; 6 STRICT_GOLD, 1 ACCEPTABLE, 133 UNRESOLVED; 2 tamamen eşleşmiş soru; yalnız FTR-009 primary retrieval metric için uygun (`n=1`). Crosswalk asistan desteklidir, bağımsız uzman adjudikasyonu değildir.

## Yöntem

RRF ayarları koddan alınır ve çalışma anında assert edilir: Dense Top-40, BM25 Top-40, `rrf_k=60`, Dense ağırlığı `1.0`, BM25 ağırlığı `0.85`, RRF kalite cezası açık ve BM25 bibliography/reference cezası `0.25`. BM25 `k1=1.5`, `b=0.75`, İngilizce Snowball stemming ve başlık tekrar sayısı `0` kullanır. BM25 puanlaması chunk metnini indeksler; `section`/`subsection` metadata’sı chunk rolü ve reference cezası için kullanılır. `metadata_mode="all"`, ayrı Bidirectional RAG A–F/Kaggle memory protokolüne aittir; bu memory’siz Kev deneyi için geçerli değildir. Üretim BM25 davranışı değiştirilmemiştir.

Kev, `jaredpalmer/kev-0.8b@9a45d25e` checkpoint’i ve Kev `kev-1.0` server koduyla sabitlenir. Kev System One `POST /v1/systemone` API’si tek state içinde dört bağımsız `score` sorusunu destekler. Bir candidate başına bir istek, toplam 1.500 istek ve her istekte dört ölçüt kullanılır. Kev `score` alanı seviyelerin beklenen indeksidir (`0..4`); yalnız bu indeks `4`’e bölünerek 0–1’e alınır. Olasılıklar dağılım olarak kaydedilir, Jev olasılığı gibi değerlendirilmez. Yanıttaki legend dondurulmuş beş seviyeli rubrikle eşleşmezse kayıt reddedilir.

E3:

```text
E3 = 0.25*R + 0.40*E + 0.20*S + 0.15*U
```

Eşit E3 puanlarında ilk RRF sırası korunur. Dört beş-seviyeli rubrik metni `config.json` içinde sabittir.

## Colab’ı ilk kez kullanma

### 1. Notebook’u aç

1. Tarayıcıda [Google Colab’ı açın](https://colab.research.google.com) ve Google hesabınızla kendiniz giriş yapın. Parola veya doğrulama kodunuzu kimseyle paylaşmayın.
2. `File > Open notebook > GitHub` bölümüne gidin. `MertAytc/FTR-RAG` deposunu seçin; branch olarak `codex/ftr-kev-75-experiment`, dosya olarak `experiments/ftr_kev_75/ftr_kev_75_colab.ipynb` seçin. Bu seçenek görünmüyorsa GitHub branch’inde notebook dosyasını açıp `Raw` içeriğini indirin, Colab’da `File > Upload notebook` ile yükleyin.
3. Notebook’a `FTR Kev 75 Pilot` adını verin.

### 2. Ücretsiz GPU’yu seçin

`Runtime > Change runtime type` menüsünden donanım hızlandırıcısı olarak GPU’yu seçin. Yalnız Colab’ın ücretsiz olarak sunduğu GPU’yu kullanın; ücretli plan, premium GPU veya ücretli API seçmeyin. Ücretsiz GPU listelenmiyorsa CPU smoke testinden sonra notebook tahmini süreyi hesaplar. CPU tahmini bir saati geçerse batch hücresi durur; yeni karar vermeden uzun çalıştırma yapmayın.

Notebook ilk runtime hücresinde Python, GPU modeli/belleği, RAM ve boş diski kontrol eder. Kev-0.8B’yi yalnız runtime GPU belleği ve sağlık kontrolü uygunsa başlatır. Kev model kartı 4 GB GPU’yu minimum olarak belirtir ve Kev-0.8B için 3,8 GB resident GPU belleği raporlar; notebook kullanılabilir belleği ayrıca kontrol eder, garanti varsaymaz.

### 3. Google Drive seçeneği

Drive’a bağlanmak zorunlu değildir. Colab runtime sıfırlanırsa `/content` altındaki ara dosyalar silinir. Uzun çalışmada checkpoint’i korumak istiyorsanız notebook’un ilk hücresindeki `USE_DRIVE_FOR_OUTPUTS` değerini `True` yapıp hücreyi çalıştırın ve Google’ın açtığı Drive bağlantısını kendi hesabınızla onaylayın. Drive’a yalnız `outputs/ftr_kev_75_YYYYMMDD/` içindeki deney çıktıları yazılır; corpus, soru/pasaj metni, Dense index ve model ağırlıkları Drive’a kopyalanmaz. Drive kullanmak istemiyorsanız `False` bırakın ve son hücrede sonuç zip dosyasını indirin.

Notebook çıktıları soru veya pasaj metni içermez. Notebook’u kaydederken isterseniz Colab `Edit > Notebook settings > Omit code cell output when saving` seçeneğini açın.

## Notebook hücreleri

Hücreleri sırayla çalıştırın. Hücre başındaki kısa Türkçe açıklama beklenen çıktıyı ve yaygın hatayı belirtir.

| Hücre | Ne yapar | Beklenen çıktı / tipik sorun |
|---|---|---|
| 1 | Kapsamı, izin sınırını ve Drive tercihini gösterir; istenirse Drive’ı bağlar. | Yalnız bu pilot ve çıktı klasörü kapsamı yazdırılır. Google hesabı onayını kendiniz yapın. |
| 2 | Python, GPU belleği, RAM ve boş diski kontrol eder. | Python 3.12/3.13 ve GPU bilgisi görünür. Uyumlu değilse Kev kurulum hücresi durur. |
| 3 | FTR-RAG branch/commit temelini ve Kev repo pinini kontrol eder. | Özellik branch’i ve izin commit’inin ancestor olduğu doğrulanır. Yanlış branch’te clone adımını tekrar edin. |
| 4 | FTR bağımlılıklarını, Ollama’yı ve Kev’in `kev-1.0` kodunu kurar; Qwen3 embedding, Qwen3 8B ve Kev checkpoint’ini indirir. | Ücretsiz runtime’da model indirmeleri tamamlanır. Disk yetersizse ücretli runtime seçmeyin; hücrede belirtilen disk hatasını raporlayın. |
| 5 | Split, 86 chunk dosyası, birleşik hash, v9 manifesti ve FTR-009 gold ID’sini doğrular. | 75/75 ID ve 13.894 chunk doğrulanır. Hash farkı varsa çalıştırmayı durdurun. |
| 6 | Yeni `/content/ftr_kev_75/dense_index` konumunda Dense index’i kurar veya ID’leri doğrulanmış index’i kullanır. | 13.894 ID’li yalnız deney index’i. Uyuşmayan klasör varsa silmez; yeni çalışma klasörü seçin. |
| 7 | Yerel Ollama, embedding modeli ve gerçek RRF yolunun sağlık/ayar kontrolünü yapar. | Ollama `127.0.0.1` üzerinde; Top-40/40, k=60, 1.00/0.85 assert edilir. Ollama yanıt vermiyorsa server hücresini yeniden başlatın. |
| 8 | Kev server’ı Colab runtime içinde `127.0.0.1:8008` üzerinde başlatır ve `/v1/models` kontrolü yapar. | Sabit Kev modeli ve cihaz türü görülür. Sağlık kontrolü başarısızsa model belleği veya kurulum logunu kontrol edin; logta soru/pasaj yoktur. |
| 9 | FTR-001’in ilk RRF adayını kullanarak tek istek, dört ölçüt smoke test yapar. | Yalnız soru ID’si, chunk ID’si, model/şema, gecikme ve başarılı ölçüt sayısı görünür; metin yazdırılmaz. Başarısızsa 75’lik batch başlamaz. |
| 10 | FTR-001 için RRF Top-20 ID listesini ve aday sayısını önizler. | 20 benzersiz chunk ID’si; pasaj metni yazdırılmaz. ID uyumsuzluğunda durun. |
| 11 | Eksik kayıtlar için Kev puanlamasını çalıştırır. | Soru başına checkpoint ilerlemesi. `raw_scores.jsonl` kayıtları ID-temelli idempotenttir. |
| 12 | Başarılı/eksik/hatalı kayıtları sayar ve devam ettirme komutunu gösterir. | Bitmiş soru-pasaj kayıtları atlanır; başarısız olanlar tekrar denenir. Runtime sıfırlanırsa 2–8’i yeniden çalıştırıp bu hücreden devam edin. |
| 13 | Rank, tie, skor dağılımı ve gold-eligible metrikleri hesaplar. | Recall/Hit/MRR yalnız v9 eligible soru FTR-009 için `n=1` tanımlayıcı olarak raporlanır. |
| 14 | Yalnız deney çıktılarını Drive’a kopyalar veya bir zip dosyası indirir. | Rapor, JSONL, CSV ve config alınır. Ham soru/pasaj ve index dahil edilmez. |

## Colab runtime ve veri akışı

Notebook FTR-RAG’ı `codex/ftr-kev-75-experiment` branch’inden, Kev’i `kev-1.0` commit’inden alır. Python sürümü Kev gereksinimine göre kontrol edilir; Kev `uv` ile kendi `.venv` ortamında Python 3.13 kullanır, Colab’ın sistem Python’ı değiştirilmez. API anahtarı gerekmez.

RRF için mevcut repo kodundaki `process_query` yerel Ollama `qwen3:8b` sorgu işleme yolunu kullanır; Dense embedding de yerel Ollama `qwen3-embedding:0.6b` üzerinden yapılır. Bu yüzden Ollama server’ı ve iki modeli Colab runtime içinde yerel çalıştırmak gerekir. Kev ayrı yerel server’dır. Hiçbir soru veya pasaj başka model/API sağlayıcısına gönderilmez.

Yaklaşık doğrulanmış model indirme büyüklükleri: Kev checkpoint arşivi 45.813.161 bayt; Qwen3.5-0.8B taban ağırlıkları 1.746.942.600 bayt; Qwen3 8B Ollama modeli yaklaşık 5,2 GB; mevcut Ollama Qwen3 embedding etiketi bu yerel makinede 639 MB görünüyordu. Colab’da indirme öncesi model/runtime metadata’sı yeniden kaydedilir. Bunlar ücretsiz runtime’da gerçekleşir; ücretli GPU/API seçilmez.

## Çıktı ve devam

Çıktılar yeni tarihli `outputs/ftr_kev_75_YYYYMMDD/` dizininde tutulur. `raw_scores.jsonl` soru ve pasaj metnini içermez; yalnız soru/chunk ID’si, rank, ham Kev score/probability/legend, normalize edilmiş score, E3, usage, latency, model ve hata/yeniden deneme durumunu yazar. Checkpoint’te bitmiş `(question_id, chunk_id)` kayıtları tekrar üretilmez.

Colab oturumu kapanırsa Drive’da checkpoint varsa FTR-RAG ve Kev kurulumunu, Ollama modellerini ve Dense index’i yeniden hazır edin; retrieval ID havuzlarını yeniden üretin ve batch hücresini çalıştırın. Script başarılı skor ID’lerini atlayıp eksik/hatalı kayıtları sürdürür. Drive checkpoint’i yoksa önceki `/content` çıktıları kaybolur ve çalışma baştan yapılır.

Çıktıda question/passsage metni yoktur. `human_review_blinded.csv` metinsiz ID/rank tablosudur; fizyoterapist incelemesi yapılmış olduğu anlamına gelmez. İki bağımsız fizyoterapist değerlendirmesi gerçekleşmedikçe raporda yapılmış gibi gösterilmez.
