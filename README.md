# Rock ve Metal Müziğin Akustik Evrimi (2000-2023)

Büyük Veriye Giriş dersi projesi. Spotify'ın yaklaşık 1 milyon şarkılık veri seti üzerinde PySpark ile rock ve metal alt türlerinin ses özelliklerinin zaman içindeki değişimi, kümelenmesi, türler arası ağlar ve popülerlik incelenir.

## Araştırma soruları
| | Soru | Yöntem |
|---|---|---|
| RQ1 | Ses özellikleri 2000-2023 arasında nasıl değişti? | Yıllık ortalamalar, doğrusal trend testi |
| RQ2 | Alt türler sadece sesten ayrışıyor mu? | Spark MLlib K-Means, silhouette, NMI/ARI, PCA |
| RQ3 | Türler nasıl bir ağ oluşturuyor, alt türler yaklaşıyor mu? | Ses benzerliği ağı, sanatçı paylaşım ağı, modularity, Spearman, homojenleşme trendi |
| RQ4 | Popülerliği ne açıklıyor? | Spark MLlib Random Forest |

Ek olarak: **Spark Structured Streaming** demosu (veri yıl yıl akıyormuş gibi işlenir) ve **etkileşimli dashboard** (`outputs/interaktif/dashboard.html`).

## Çalıştırma
`rock_metal_evolution.ipynb` dosyasını açıp *Run All*.

- **Veri indirmeye gerek yok.** Analiz `data_processed/` klasöründeki küçük dosyalarla çalışır.
- **Colab:** Notebook'u tek başına açsanız bile ilk hücre repo'yu GitHub'dan kendisi çeker (repo herkese açık olmalı) ve Java ile PySpark'ı kurar.
- **Kaggle:** Aynı şekilde çalışır, sağ panelde *Internet: On* olmalı.
- **Yerel:** Java 17+ ve `pip install -r requirements.txt`. Windows'ta Spark'ın Parquet yazması için `winutils` gerekebilir, Colab daha zahmetsiz.

## Klasör yapısı
```
rock_metal_evolution.ipynb   adımları sırayla çalıştırıp sonuçları gösteren notebook
src/rockmetal/
    config.py      sabitler: yollar, sütunlar, tür aileleri, renkler
    env.py         Java/PySpark kurulumu, Spark oturumu
    data.py        ham veriyi işleme (Spark), işlenmiş dosyaları üretme ve yükleme
    analysis.py    trendler, kümeleme, homojenleşme, popülerlik modeli
    networks.py    ses benzerliği ağı, sanatçı paylaşım ağı
    streaming.py   Spark Structured Streaming demosu
    plots.py       rapor grafikleri (PNG)
    dashboard.py   etkileşimli HTML dashboard
    results.py     tabloları (CSV) ve özet rakamları (JSON) kaydetme
data_processed/  işlenmiş veri (repo'da)
outputs/         sonuçlar: grafikler/ (PNG), tablolar/ (CSV), interaktif/ (HTML), sonuclar.json
data/, work/     ham veri ve Spark ara dosyaları (repo'ya girmez)
```

## Veri
Kaynak: [Spotify 1 Million Tracks (Kaggle)](https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks)

| Dosya | İçerik |
|---|---|
| `rock_metal_tracks.parquet` | Rock/metal şarkıları ve ses özellikleri |
| `genre_year_counts.parquet` | Tüm türler: tür x yıl şarkı sayıları |
| `genre_profiles.parquet` | Tüm türler: ortalama (standartlaştırılmış) ses profili |
| `artist_genres.parquet` | Tüm türler: sanatçı x tür şarkı sayısı |
| `metadata.json` | Kaynak, üretim tarihi, uygulanan filtreler |

Bu dosyalar ham verinin PySpark ile bir kez işlenmesiyle üretildi. Ham 1 milyon satırdan baştan üretmek için notebook'un 1. bölümünde `FORCE_RAW = True` yapın (ya da CSV'yi `data/` klasörüne koyun). Notebook ham veriyi Kaggle'dan kendisi indirir (hesap gerekmez), işler ve `data_processed/` dosyalarını yeniden yazar.
