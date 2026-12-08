# BİL482 teslim hazırlığı · Robot komutlarının sınıflandırılması

Rapor ve sunum ekip tarafından hazırlanıyor. Tek ZIP tesliminden önce en az 10 sayfalık proje raporunu `submission/report.pdf`, sunumu `submission/presentation.pptx` veya `submission/presentation.pdf` olarak ekleyin. Teslim zamanı 9 Aralık 2026, 23.00 (Türkiye saati).

| Konum | İçerik |
| --- | --- |
| `BIL482_Robot_Command_Classification.ipynb` | Açıklamalar, kayıtlı deneyler ve gerçek checkpoint değerlendirmesi |
| `checklists/` | [Teslim](checklists/SUBMISSION_CHECKLIST.md), [rapor](checklists/REPORT_CHECKLIST.md) ve [sunum](checklists/PRESENTATION_CHECKLIST.md) kontrol listeleri |
| `dataset/` | Sabit CSV bölümleri, özet, etiket eşlemesi ve veri kaynakları |
| `figures/` | 300 dpi grafikler ve temsili mimari şemalar |
| `results/` | Deney CSV/JSON verileri, iki Pi ölçümü ve tahminleri |
| `source/scripts/` | Yeniden üretim için mevcut proje betiklerinin kopyası |
| `requirements/` | Veri, ML, Transformer, export ve Pi bağımlılıkları |

## Colab ve yerel Jupyter

- **Google Colab doğrudan bağlantısı:** https://colab.research.google.com/drive/1Lm6t5Wq7WYhhthO7SGeq79CvxHWwj7ou (Notebook Colab'da açıldığında proje deposunu ve `submission/dataset/` altındaki CSV dosyalarını otomatik olarak klonlar; ayrıca Drive bağlamak gerekmez.)
- İsteğe bağlı olarak hazırlık dizinini Drive'a kopyalayıp ilk hücrede `MOUNT_DRIVE = True` yapabilirsiniz.
- Yerelde Python 3.10+ ile `python -m pip install -r requirements/requirements-notebook.txt notebook` komutunu çalıştırıp Jupyter'ı teslim dizininden başlatın; yerel `submission/` dosyaları otomatik algılanır.

## Evaluation mode

İlk hücrenin varsayılanı `evaluation` değeridir. Boş model yolu ile arşiv tabloları ve grafikler gösterilir. Tokenizer örneği için notebook Hugging Face'e erişmeyi dener. Eğitilmiş modeller mevcutsa dört modelin tüm test bölümü için tahminleri yeniden üretilir ve ölçülen değerler arşivle karşılaştırılır.

1. Ekipteki güvenilir `mertcan-alfred-deployment.zip` arşivinden yalnızca `models/` dizinini ayrı bir klasöre çıkarın. Yerel proje kopyasındaki arşiv `artifacts/handover/` altındadır. Arşiv SHA-256 değeri `0324d92127d5f689952bda8fcf28cdd6ce15749f2b30ec1a81935862d8fb2493`.
2. Notebook'ta `MODEL_DIR` alanını çıkarılan `models/` klasörüne ayarlayın. Alternatif olarak o klasörü teslim dizininin içine koyabilirsiniz. Beklenen düzen `ml/{logistic_regression,linear_svc}.joblib` ve `{bert-base-uncased,distilbert-base-uncased}/best_model/` biçimindedir.
3. Yalnızca ekipten sağlanan güvenilir joblib dosyalarını yükleyin. Checkpoint'ler Git ve hazırlık ZIP'i dışında tutulur. Arşivdeki ölçüm tabloları ağırlıklar olmadan okunabilir.

## Training mode

`MODE = "training"` seçin ve GPU runtime açın. Notebook klasik ML seçimini ve her iki Transformer fine-tuning'ini kaydedilmiş ayarlarla tekrarlar. Yeni ağırlıklar ve eğriler her koşu için ayrı `runs/training-*/` dizinine yazılır. Transformer başlangıç ağırlıkları için Hugging Face erişimi gerekir. Test sonuçları yeni tahminlerden hesaplanır. Donanım ve precision değişimleri tekrarın sayısal sonuçlarını etkileyebilir.

## Export, quantization ve Pi ölçümleri

Mevcut ölçümler notebook'un 9. bölümünde okunur. Bu komutlar isteğe bağlı yeni export üretir. Teslim kökünden bağımlılıkları yükleyip `source/` dizininden çalıştırın. `/path/to/models` yerine güvenilir model dizinini kullanın.

```sh
python -m pip install -r requirements/requirements-export.txt
cd source
python -m scripts.export_onnx --models-dir /path/to/models --output-dir ../runs/onnx --test-csv ../dataset/test.csv --report-path ../runs/fp32_verification.json
python -m scripts.quantize_onnx --onnx-dir ../runs/onnx --test-csv ../dataset/test.csv --report-path ../runs/quantization.json --summary-csv ../runs/quantization.csv
```

Benchmark yeniden çalıştırılacaksa Raspberry Pi üzerinde `scripts.benchmark_edge` ve `requirements-edge.txt` kullanılır. Arşiv koşuları `results/edge-benchmark/` ve `results/edge-benchmark-reverse/` altında ayrı tutulur.

## Paketleme

Kontrol listelerindeki rapor, sunum ve veri paylaşım maddeleri karşılandıktan sonra dört teslim bileşenini içeren tek ZIP oluşturun. Notebook yanındaki `source/`, `requirements/`, `results/` ve `figures/` dizinleri tekrar çalıştırma için ZIP içinde kalır. Yerel modeller ve yeniden eğitim çıktıları ZIP dışında tutulur.
