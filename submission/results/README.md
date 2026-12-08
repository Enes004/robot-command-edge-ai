# Kayıtlı deney sonuçları

CSV ve JSON dosyaları `main` dalındaki `c88c70d` sürümünden kopyalandı. Dört model aynı 1.879 test komutunda değerlendirildi. İki Transformer için validation Macro F1 ile seçilen checkpoint 1. epoch sonundadır.

| Dizin | İçerik |
| --- | --- |
| `comparison/` | Beş metrik, süre ve model boyutu, sınıf başına F1 |
| `ml-baselines/` | Validation hiperparametre ızgarası, test skorları, özellik ağırlıkları ve confusion matrices |
| `transformers/` | Eğitim yapılandırmaları, epoch geçmişi, token istatistikleri ve test tabloları |
| `edge-benchmark/` | Ana Pi koşusu, FP32 export doğrulaması ve INT8 raporu |
| `edge-benchmark-reverse/` | Ters sıradaki ayrı Pi koşusu |

Rapor için çizimler [figures/](../figures/) dizininde. Matris satırları gerçek sınıfı, sütunları tahmini gösterir. Normalize satırlar gerçek sınıf başına oranlardır. Model arşivi ve çalıştırma adımları [teslim rehberinde](../README.md) yer alır.
