# ALFRED komut veri seti

## Kaynak ve kullanım koşulları

Veri, Shridhar ve diğerlerinin CVPR 2020'de yayımladığı ALFRED çalışmasının Lite 2.1.0 yörünge arşivinden türetilmiştir. Her etiketli `traj_data.json` için insan yazımı `turk_annotations.anns[*].task_desc` hedefleri kullanılmıştır. Üst düzey `task_type` alanı bulunmayan 971 resmi test yörüngesi atlanmıştır. Bu sınıflandırma projesi kendi bölümlerini oluşturur. [Makale](https://openaccess.thecvf.com/content_CVPR_2020/html/Shridhar_ALFRED_A_Benchmark_for_Interpreting_Grounded_Instructions_for_Everyday_Tasks_CVPR_2020_paper.html) · [Resmi veri belgeleri](https://github.com/askforalfred/alfred/blob/master/data/README.md) · [İndirme betiği](https://github.com/askforalfred/alfred/blob/master/data/download_data.sh)

ALFRED kod deposundaki LICENSE, MIT koşullarını belirtir. Lite arşivinde ayrı bir lisans dosyası bulunmamıştır. Depo lisansının indirilen anotasyonlar ve bunlardan türetilen CSV'leri yeniden dağıtma yetkisi verdiği doğrulanmamıştır. CSV'ler inceleme klasöründe yerel olarak bulunur ve Git takibi dışındadır. ZIP tesliminden önce ders kanalında paylaşım koşullarını ALFRED kaynaklarından veya hak sahibinden doğrulayın. [ALFRED depo lisansı](https://github.com/askforalfred/alfred/blob/master/LICENSE)

## Sütunlar

| Alan | Açıklama |
| --- | --- |
| `task_desc` | İngilizce komut. Çevreleyen boşluklar temizlenmiştir. Model girdisi. |
| `task_type` | Kaynaktaki sınıf adı. Model hedefi. |
| `task_id` | Kaynak görev kimliği. Gruplama ve sızıntı denetimi için kullanılır. |

| ID | Sınıf | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| 0 | `look_at_obj_in_light` | 1.527 | 192 | 189 |
| 1 | `pick_and_place_simple` | 2.317 | 290 | 290 |
| 2 | `pick_and_place_with_movable_recep` | 2.543 | 318 | 318 |
| 3 | `pick_clean_then_place_in_recep` | 2.058 | 258 | 258 |
| 4 | `pick_cool_then_place_in_recep` | 1.971 | 247 | 246 |
| 5 | `pick_heat_then_place_in_recep` | 2.035 | 255 | 255 |
| 6 | `pick_two_obj_and_place` | 2.592 | 324 | 323 |
| | **Toplam 18.806** | **15.043** | **1.884** | **1.879** |

## Ön işleme ve bölme

1. NFKC, case folding ve bir boşlukla birleştirilen sözcük ve sayı dizileri karşılaştırma anahtarı üretir. Boş komutlar çıkarılır.
2. Aynı anahtar ve etikete sahip 3.735 tekrar çıkarılır. Temsilci görev kimliği ve komut metnine göre sıralanarak seçilir. 37 çelişkili anahtara ait 125 kayıt çıkarılır.
3. Aynı göreve ait veya ortak aynı etiketli komutla bağlanan görevlerin geçişli bileşenleri beraber tutulur. Her sınıfta büyük gruplar önce, o anda satır hedefinden en uzakta kalan bölüme atanır. Hedef oranlar %80/%10/%10 ve eşit boyutlu gruplar için seed 42'dir.
4. Her bölüm yedi sınıfı içerir. Notebook tüm bölüm çiftleri için görev kimliği ve normalleştirilmiş metin kesişimlerini denetler. SHA-256 değerlerini eğitim yapılandırmalarıyla karşılaştırır.

`label_mapping.json` checkpoint'lerdeki sınıf sırasını, `summary.json` temizlik ve bölüm istatistiklerini içerir. Veri seti sahne veya annotator bağımsızlığı garantilemez. Yakın paraphrase'ler kalabilir.
