# 🧠 LLM Attention Mekanizmaları — Kapsamlı Uygulamalı Ders

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://kaggle.com)

Büyük Dil Modellerinin (LLM) temelini oluşturan **Attention (Dikkat) mekanizmalarını** sıfırdan, adım adım ve Türkçe açıklamalarla uygulayan kapsamlı bir eğitim notebook'u. Q, K, V matrislerinin oluşumundan Multi-Head Attention'a, Flash Attention'dan Mixture of Experts'e ve uçtan uca bir Soru-Cevap modeline kadar tüm temel kavramları kapsar.

---

## 📌 Proje Özeti

Bu notebook, Transformer mimarisinin kalbindeki Attention mekanizmalarını **7 bölümde** ele alarak her birini NumPy ve PyTorch ile sıfırdan kodlar. Teorik açıklamaların yanı sıra, her adımda ara çıktılar yazdırılarak mekanizmanın iç işleyişi gözle görülür hale getirilir.

## 📚 İçerik ve Bölümler

### 0. Temel Kavramlar (Basis)
**Q, K, V matrislerinin oluşumu, eğitimi ve kullanımı**

- **0.0 — Q, K, V Matrisleri:** Rastgele ağırlık matrisleri (W_q, W_k, W_v) ile başlayarak, "köpek → getirdi" dikkat ilişkisini öğreten iteratif eğitim simülasyonu (NumPy)
- **0.0.1 — Yapay Sinir Ağı ile Eğitim:** Aynı dikkat hedefini PyTorch sinir ağı ile optimize eden gerçek gradient descent eğitimi
- **0.1 — K ve V İlişkisi:** Birden fazla cümle üzerinde W_q, W_k ve W_v matrislerinin birlikte nasıl eğitildiğini gösteren genişletilmiş simülasyon
- **0.2 — Sorgu Örneği:** Eğitilmiş ağırlıkları kullanarak yeni bir sorgu üzerinde bilgi bankasından anlamsal arama yapma

### 1. Dense / Full Attention
Standart attention mekanizmasının tam uygulaması — her kelimenin diğer tüm kelimelere dikkat ettiği O(n²) karmaşıklığındaki temel yaklaşım. Attention matrisinin ısı haritası ile görselleştirilmesi.

### 2. Sparse Attention
Kayan pencere (sliding window) maskesi ile dikkat alanını daraltarak hesaplama maliyetini azaltan yaklaşım. Full Attention ile yan yana karşılaştırmalı görselleştirme.

### 3. BigBird Attention
Üç farklı maskenin birleşimi ile hem yerel hem global bağlamı yakalayan hibrit dikkat mekanizması:
- **Kayan Pencere (Window):** Yakın komşulara dikkat
- **Rastgele Bağlantılar (Random):** Uzak token'lara erişim
- **Global Token'lar:** Tüm diziye erişen özel token'lar

### 4. Flash Attention
GPU bellek hiyerarşisini (HBM vs SRAM) optimize eden FlashAttention algoritmasının kavramsal simülasyonu. Blok bazlı hesaplama ile standart (naif) yöntemi karşılaştıran detaylı adım adım çıktılar.

### 5. Multi-Head Attention (MHA)
Çoklu dikkat kafalarının paralel çalışma mantığı:
- **5.0 — Temel MHA:** Her kafanın ayrı W_q, W_k, W_v setleri ile farklılaşması
- **5.1 — Metin Üzerinde Çalışma:** Eğitilmiş çok kafalı modelle bilgi bankasında sorgu çalıştırma
- **5.2 — Özet Kod:** PyTorch ile tek başlı vs çok başlı attention karşılaştırması

### 6. Mixture of Experts (MoE)
Uzmanlar Karması mimarisi — her token için yalnızca en uygun k uzmanın aktive edildiği verimli FFN yaklaşımı. Expert, Gating Network ve MoE Layer modüllerinin PyTorch implementasyonu.

### 7. Uçtan Uca Soru-Cevap Modeli
Tüm bileşenleri birleştiren tam bir **Encoder-Decoder** simülasyonu:

```
Bağlam (Ankara'nın başkent oluşu)  +  Soru ("Ankara ne zaman başkent oldu?")
    │                                        │
    ▼                                        ▼
┌────────────────────────────────────────────────┐
│              ENCODER AŞAMASI                    │
│  Embedding → BigBird Attention → MoE FFN        │
└────────────────────┬───────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────┐
│              DECODER AŞAMASI                    │
│  Self-Attention → Cross-Attention → Kelime      │
│  (Üretilenlere)   (Bağlama bakış)   Tahmini    │
└────────────────────────────────────────────────┘
                     │
                     ▼
              Üretilen Cevap (kelime kelime)
```

## 🔧 Teknik Altyapı

| Bileşen | Teknoloji |
|:---|:---|
| Derin Öğrenme Çerçevesi | PyTorch |
| Sayısal Hesaplama | NumPy |
| Görselleştirme | Seaborn, Matplotlib |
| Geliştirme Ortamı | Kaggle Notebooks |

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Kurun

```bash
pip install torch numpy seaborn matplotlib
```

### 2. Notebook'u Çalıştırın

Notebook'u Kaggle veya Jupyter ortamında açarak hücreleri sırasıyla çalıştırın:

```bash
# Yerel ortam için
jupyter notebook llm-attention-dersi.ipynb
```

> 💡 **Not:** Notebook, Kaggle ortamında geliştirilmiştir. Tüm bağımlılıklar Kaggle'da hazır olarak bulunur.

## 🗂️ Bölüm Özet Tablosu

| # | Bölüm | Karmaşıklık | Temel Kavram |
|:---:|:---|:---:|:---|
| 0 | Basis (Q, K, V) | O(n²) | Ağırlık matrisleri, eğitim, sorgu |
| 1 | Dense / Full Attention | O(n²) | Her token tüm token'lara bakar |
| 2 | Sparse Attention | O(n·w) | Kayan pencere ile maliyet azaltma |
| 3 | BigBird Attention | O(n) | Window + Random + Global hibrit maske |
| 4 | Flash Attention | O(n²)* | GPU bellek optimizasyonu (SRAM vs HBM) |
| 5 | Multi-Head Attention | O(n²·h) | Paralel dikkat kafaları, farklı bakış açıları |
| 6 | Mixture of Experts | — | Top-k uzman seçimi ile verimli FFN |
| 7 | Uçtan Uca QnA | — | Encoder-Decoder tam pipeline |

*\*Flash Attention hesaplama karmaşıklığını değil, bellek erişimini optimize eder.*

## 📁 Proje Yapısı

```
├── llm-attention-dersi.ipynb   # Tüm bölümleri içeren ana notebook
└── README.md                    # Proje dokümantasyonu
```

## 📜 Lisans

Bu proje açık kaynaklıdır ve [MIT Lisansı](LICENSE) altında sunulmaktadır.
