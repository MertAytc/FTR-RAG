# FTR Kev 75 — kuru çalışma raporu

**Tarih:** 2026-12-12 (Europe/Istanbul)  
**Kod dalı:** `codex/ftr-kev-75-experiment` (şu an yerel; Colab'dan clone edilebilmesi için bu deney dalına ayrıca yayınlanması gerekir; `last_version_main` hedeflenmeyecek).

## Sabitlenen veri ve gold durumu

- Soru split'i: sıralı `FTR-001`–`FTR-075`, 75 soru; SHA-256 `07aa83676e236d5cccb6f61d615e7f8c770c3bb0967c3bef034101847e3a9e72`.
- Deney corpus'u mevcut `data/processed/chunks/`: 86 JSON, 13.894 benzersiz chunk, 219.015.193 bayt. Birleşik hash `4eb569e5e1ea6ad40c00acf1794d740d0e039b4919a25c75e7bd36ec53731419`; 86 dosyanın ayrı hash ve boyutları `manifest.json` ve `manifest.csv` içinde. Bu, eski 13.895 workbook-metadata snapshot'ı değildir.
- V9 crosswalk dosya hash'leri config'te sabit: manifest `5b927f3f…82789f64`, component crosswalk `b339cbe9…1aa31bcf`, eligibility `f64060df…40f71dd0`. Sayılar: 140 gerekli bileşen; 6 STRICT_GOLD, 1 ACCEPTABLE, 133 UNRESOLVED; 2 tamamen eşleşmiş soru; primary retrieval metric için yalnız FTR-009 uygun (n=1).
- FTR-009 gold chunk `61d9683f478b91e26d738c7e` mevcut corpus'ta. Uygun gold ID eksiği yok. Crosswalk'ta referans verilen toplam 27 farklı literal ID'nin 25'i mevcut; eksik iki ID `b91e143bcc8c39ba079ceb6a` (FTR-011) ve `bbc8c9f17398c1ca414e357c` (FTR-006), ikisi de `UNRESOLVED`. Bunlar eligible gold sayılmayacak; başka yerden tamamlanmayacak ve ID eşlemesi yapılmayacak.

## Retrieval ve Kev yöntemi

- Baseline, deney anında repodaki gerçek Dense Top-40 + BM25 Top-40 weighted RRF: `rrf_k=60`, Dense `1.0`, BM25 `0.85`; BM25 `k1=1.5`, `b=0.75`, stemming açık, title repeat 0, indekslenen metin chunk text. Section/subsection yalnız referans sınıflandırma/ceza için kullanılıyor. Aday havuzu 20 benzersiz ID; Kev aynı ID'leri koruyacak; eşit E3 puanında RRF sırası korunacak.
- `metadata_mode="all"` ayrı Bidirectional RAG A–F/Kaggle memory protokolüne ait; bu deneyde memory kolu yok. Üretim BM25 davranışı değiştirilmiyor.
- Kev resmi `POST /v1/systemone` çağrısında tek soru/pasaj durumu ve dört bağımsız score rubriğini birlikte alabiliyor. Skor, sıralı beş legend seviyesinin beklenen indeksidir; `score/4` normalize ediliyor. Jev ile kalibrasyon eşitliği iddia edilmiyor. Rubrik ve `R=.25, E=.40, S=.20, U=.15` ağırlıkları config'te sabit.
- Kev kodu `kev-1.0` commit `6b719c3c3f367295f6ef336f4f751cf5ff970abc`; model `jaredpalmer/kev-0.8b@9a45d25e`, taban `Qwen/Qwen3.5-0.8B-Base@dc7cdfe2`. Model kartı yaklaşık 4 GB GPU belleği öneriyor; Colab GPU/VRAM uygunluğu henüz ölçülmedi, sığacağı garanti edilmiyor. Kev API dört skoru tek istekle alırsa 75×20 = 1.500 istek (6.000 ölçüt skoru).
- Smokedan önce toplam çalışma süresi bilinmiyor. Gerçek süre, Colab donanım kontrolü, gerçek Kev server health ve tek pasaj smoke gecikmesi ölçülünce hesaplanacak; ücretsiz GPU yoksa CPU tahmini 1 saati aşarsa toplu çağrılar başlamadan duracak.

## Colab aktarımı, sınırlar ve çıktılar

Google-hosted Colab bu pilot için yetkilidir. Colab runtime'a FTR-RAG kodu ve sabit corpus/soru/crosswalk dosyaları, ayrıca Kev kodu ile gerekli model ağırlıkları alınır. Ollama embedding/sorgu modeli ve Kev servisi aynı Colab runtime'ında `127.0.0.1`'e bağlanır; soru/pasaj için harici LLM/API kullanılmaz. Drive varsayılan kapalıdır; açılırsa yalnız deney çıktıları yazılır. Ücretli GPU/API kullanılmaz.

Kuru çalışma öncesi yerel doğrulama: giriş hash/count kontrolleri başarılı; 14 notebook kod hücresi derlenebilir; üç Python modülü `py_compile` kontrolünden geçti. Henüz Dense index kurulmadı, Ollama/Kev modeli indirilmedi, retrieval/smoke/batch çalıştırılmadı. Dolayısıyla aşağıdaki execution gate'leri kapalı kalır: index, model/runtime kimlikleri, smoke ve batch.

Hazırlanan deney dosyaları: `README.md`, `config.json`, `manifest.json`, `manifest.csv`, `ftr_kev_75_colab.ipynb`, `run_experiment.py`, `score_and_rerank.py`, `evaluate_results.py`. Tarihli sonuç dizini `outputs/ftr_kev_75_20261212/`; smoke ve batch sonrası oluşturulacak.

**Sıradaki gate:** bu `codex/` dalını GitHub'a yayınlayıp Colab notebook'unda önce tek soru/tek pasaj smoke testini çalıştırmak. Başarı ve süre ölçümü gelmeden 75 soruluk batch başlatılmaz.
