# Rock ve Metal Müziğin Akustik Evrimi (2000-2023)

Büyük Veriye Giriş dersi projesi. Spotify'ın yaklaşık 1 milyon şarkılık veri seti üzerinde PySpark ile rock/metal alt türlerinin ses özelliklerinin zaman içindeki değişimi, kümelenmesi ve türler arası benzerlik ağı incelenir.

## Veri
Kaynak: [Spotify 1 Million Tracks (Kaggle)](https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks), yaklaşık 1 milyon şarkı, 2000-2023.

**Projeyi çalıştırmak için veri indirmeniz gerekmez.** Analiz için gereken işlenmiş veri `data_processed/` klasöründe:

| Dosya | İçerik |
|---|---|
| `rock_metal_tracks.parquet` | Rock/metal şarkıları ve ses özellikleri |
| `genre_year_counts.parquet` | Tüm türler için tür x yıl şarkı sayıları |
| `genre_profiles.parquet` | Tüm türlerin ortalama (standartlaştırılmış) ses profili |
| `metadata.json` | Kaynak, üretim tarihi, uygulanan filtreler |

Bu dosyalar ham verinin PySpark ile bir kez işlenmesiyle üretildi. Ham veriden baştan üretmek isterseniz notebook'un 1. bölümünde `FORCE_RAW = True` yapın (ya da CSV'yi `data/` klasörüne koyun); notebook ham veriyi Kaggle'dan kendisi indirir, işler ve `data_processed/` dosyalarını yeniden yazar.

## Çalıştırma
`rock_metal_evolution.ipynb` dosyasını açıp *Run All*. Colab, Kaggle veya kendi bilgisayarınızda çalışır. Gereken tek şey Java 17+ (Colab ve Kaggle'da ilk hücre kendisi kurar). Yerelde: `pip install -r requirements.txt`.

## İçerik
| Bölüm | Soru | Yöntem |
|---|---|---|
| 1 | Veri yükleme, temizlik | Spark DataFrame, CSV ve Parquet karşılaştırması |
| 4 | RQ1: Ses özellikleri yıllara göre nasıl değişti? | Yıllık ortalamalar, doğrusal trend testi |
| 5 | RQ2: Alt türler kendiliğinden ayrışıyor mu? | Spark MLlib K-Means, silhouette, NMI/ARI, PCA |
| 6 | RQ3: Türler arası benzerlik ağı, homojenleşme | Cosine benzerliği, kNN grafı, modularity toplulukları |
| 7 | RQ4: Popülerliği ne açıklıyor? | Spark MLlib Random Forest |

Grafikler `outputs/` klasörüne PNG olarak, etkileşimli tür ağı `outputs/tur_agi.html` olarak kaydedilir.
