# Rapor görselleri

| İçerik | Dosyalar |
| --- | --- |
| Temsili yöntem şemaları | `overall_architecture.png`, `preprocessing_flow.png`, `logistic_regression_architecture.png`, `linear_svm_architecture.png`, `transformer_encoder.png`, `bert_vs_distilbert_architecture.png` |
| Veri seti | `dataset_class_distribution.png`, `dataset_command_lengths.png`, `embedding_pca.png` |
| Dört modelin sonuçları | `confusion_matrices.png`, `model_comparison.png`, `per_class_f1.png`, `training_curves.png` |
| Raspberry Pi 5 ana koşusu | `latency_comparison.png`, `size_and_ram_comparison.png`, `fp32_vs_int8_impact.png`, `tradeoff_f1_vs_latency.png`, `per_class_f1_6models.png`, `confusion_int8_normalized.png` |

Notebook, veri ve model karşılaştırma çizimlerini yerel CSV ve JSON dosyalarından oluşturur. PCA, orijinal DistilBERT ile her sınıftan 50 test örneğini kullanır (seed 42). Pi çizimleri ana koşunun kayıtlı 300 dpi PNG dosyalarıdır. Ters sıra ölçümü notebook'un 9. bölümünde ayrı bir tabloda yer alır.
