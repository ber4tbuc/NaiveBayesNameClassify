# Türkçe İsim Cinsiyet Tahmin Sistemi

Multinomial Naive Bayes algoritması kullanarak Türkçe isimlerin erkek mi kız mı olduğunu tahmin eden bir makine öğrenmesi projesi.

## 📋 İçindekiler

- [Proje Hakkında](#proje-hakkında)
- [Algoritma: Multinomial Naive Bayes](#algoritma-multinomial-naive-bayes)
- [Matematiksel Formüller](#matematiksel-formüller)
- [Veri Seti](#veri-seti)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Performans](#performans)
- [Sınırlamalar ve %70 Doğruluk Nedenleri](#sınırlamalar-ve-70-doğruluk-nedenleri)
- [Proje Yapısı](#proje-yapısı)

## 🎯 Proje Hakkında

Bu proje, Cornell Üniversitesi'nin CS4780 dersindeki Multinomial Naive Bayes formüllerine göre geliştirilmiştir. Model, Türkçe isimlerin harf dağılımlarını analiz ederek cinsiyet tahmini yapar.

**Kaynak:** [Cornell University - Naive Bayes Lecture Notes](https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html)

## 🧮 Algoritma: Multinomial Naive Bayes

### Temel Mantık

Multinomial Naive Bayes, **harf sayılarını (counts)** kullanarak çalışır. Her isim için 29 boyutlu bir vektör oluşturulur (Türkçe alfabedeki 29 harf için).

**Örnek:**
- "AHMET" → [A:1, B:0, C:0, ..., H:1, M:1, E:1, T:1, ...]
- "AYŞE" → [A:1, B:0, C:0, ..., Y:1, Ş:1, E:1, ...]

Model, erkek ve kız isimlerinde her harfin **kaç kere geçtiğini** sayar ve bu bilgiyi kullanarak tahmin yapar.

### Bayes'e Göre Harf Sayma

Multinomial Naive Bayes'de:
- Her harf (α) için, o harfin **erkek isimlerinde** ve **kız isimlerinde** kaç kere geçtiğini sayarız
- Bu sayılar, o harfin olasılığını (θ_αc) hesaplamak için kullanılır
- Örneğin: "A" harfi erkek isimlerinde 500 kere, kız isimlerinde 400 kere geçiyorsa, model bunu öğrenir

## 📐 Matematiksel Formüller

### 1. Önsel Olasılık (Prior Probability)

```
π^c = P(y=c) = n_c / n
```

- `n_c`: c sınıfındaki (erkek/kız) örnek sayısı
- `n`: Toplam örnek sayısı

### 2. Harf Olasılığı (Feature Probability)

```
θ_αc = (∑ni=1 I(yi=c)xiα + l) / (∑ni=1 I(yi=c)mi + l·d)
```

- `θ_αc`: α harfinin c sınıfındaki (erkek/kız) olasılığı
- `xiα`: i. isimde α harfinin kaç kere geçtiği
- `mi`: i. ismin toplam harf sayısı
- `l`: Laplace smoothing parametresi (varsayılan: 1.0)
- `d`: Vocabulary size (29 - Türkçe alfabedeki harf sayısı)

**Açıklama:**
- Pay: Tüm erkek/kız isimlerinde α harfinin toplam geçme sayısı + smoothing
- Payda: Tüm erkek/kız isimlerinin toplam harf sayısı + smoothing × harf sayısı

### 3. Tahmin (Prediction)

```
argmax_c P(y=c|x) ∝ argmax_c π^c * ∏α=1^d θ^αc^x_α
```

Log space'de (sayısal kararlılık için):

```
argmax_c log(P(y=c|x)) = argmax_c [log(π^c) + ∑α=1^d x_α * log(θ_αc)]
```

- `x_α`: Tahmin edilecek isimde α harfinin kaç kere geçtiği
- En yüksek olasılığa sahip sınıf (erkek/kız) seçilir

## 📊 Veri Seti

- **Erkek isimleri:** 400 benzersiz isim
- **Kız isimleri:** 400 benzersiz isim
- **Toplam:** 800 isim
- **Train/Test Split:** %80 eğitim, %20 test

## 🚀 Kurulum

### Gereksinimler

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
numpy>=1.20.0
```

### Model Eğitimi

```bash
python train_model.py
```

Bu komut:
1. Veri setini yükler
2. Her ismi 29 boyutlu harf sayı vektörüne dönüştürür
3. Modeli eğitir
4. Test setinde doğruluğu hesaplar
5. Modeli `model.pkl` dosyasına kaydeder

## 💻 Kullanım

### Tahmin Yapma

```bash
python predict.py
```

Örnek kullanım:
```
Isim: Ahmet
Tahmin: ERKEK
Guven: %85.3

Isim: Ayşe
Tahmin: KIZ
Guven: %92.1
```

### Python'da Kullanım

```python
from predict import tahmin_et

cinsiyet, olasilik = tahmin_et("Mehmet")
print(f"{cinsiyet}: %{olasilik:.1f}")
# Çıktı: ERKEK: %88.5
```

## 📈 Performans

- **Genel Doğruluk:** %71.25
- **Erkek İsimleri Doğruluğu:** %66.23
- **Kız İsimleri Doğruluğu:** %75.90

### Performans Analizi

Model, kız isimlerini erkek isimlerinden daha iyi tahmin ediyor. Bunun nedeni:
- Kız isimlerinde daha belirgin harf kalıpları olması (örn: -a, -e ile biten isimler)
- Erkek isimlerinde daha çeşitli harf dağılımları

## ⚠️ Sınırlamalar ve %70 Doğruluk Nedenleri

### 1. Sadece Harf Sayıları Kullanılıyor, Harf Sırası Yok

**Problem:**
- "AHMET" ve "TEMHA" aynı harf sayılarına sahip; model bunları ayırt edemez
- Harf sırası ve pozisyon bilgisi kullanılmıyor

**Örnek:**
```
"AHMET" → [A:1, H:1, M:1, E:1, T:1]
"TEMHA" → [A:1, H:1, M:1, E:1, T:1]  # Aynı vektör!
```

### 2. Naive Bayes Varsayımı

**Problem:**
- Her harfin bağımsız olduğu varsayılıyor
- Gerçekte harfler birbirine bağlı (örneğin "Ş" harfinden sonra genellikle sesli harf gelir)

**Etkisi:**
- Model, harfler arasındaki bağımlılıkları öğrenemez
- Bu, tahmin doğruluğunu düşürür

### 3. Pozisyon Bilgisi Yok

**Problem:**
- Son harf, ilk harf, son 2-3 harf gibi bilgiler önemli ama kullanılmıyor
- Örneğin: Türkçe'de "-a" ile biten isimler genellikle kız ismidir

**Örnek:**
- "Ayşe" → son harf "E" (kız isimlerinde yaygın)
- "Mehmet" → son harf "T" (erkek isimlerinde yaygın)

Model bu bilgiyi kullanmıyor, sadece toplam harf sayılarına bakıyor.

### 4. Unisex/Benzer İsimler

**Problem:**
- Bazı isimler hem erkek hem kız için kullanılabiliyor
- Bazı isimlerin harf dağılımları çok benzer

**Örnek Yanlış Tahminler:**
- "Ebru" → Kız ama Erkek tahmin edilmiş
- "Emir" → Erkek ama Kız tahmin edilmiş
- "Derya" → Kız ama Erkek tahmin edilmiş

Bu isimlerin harf dağılımları belirsiz olduğu için model yanlış tahmin yapıyor.

## 🔧 Proje Yapısı

```
naivebayes/
├── data.py                      # Veri seti (400 erkek + 400 kız ismi)
├── multinomial_naive_bayes.py   # Multinomial Naive Bayes implementasyonu
├── train_model.py               # Model eğitimi
├── predict.py                   # Tahmin yapma
├── gaussian_naive_bayes.py      # Gaussian Naive Bayes (eski versiyon)
├── model.pkl                    # Eğitilmiş model (train_model.py çalıştırıldıktan sonra oluşur)
├── requirements.txt             # Python bağımlılıkları
└── README.md                    # Bu dosya
```

## 📚 Kaynaklar

- [Cornell University - Naive Bayes Lecture Notes](https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html)
- Multinomial Naive Bayes formülleri ve teorisi

## 🎓 Öğrenilenler

1. **Multinomial Naive Bayes:** Harf sayılarını kullanarak sınıflandırma
2. **Laplace Smoothing:** Sıfır olasılık problemini çözme
3. **Log Space Hesaplama:** Sayısal kararlılık için log olasılıkları kullanma
4. **Türkçe Karakter İşleme:** 29 harfli Türkçe alfabeyi doğru şekilde kullanma

## 🔮 Gelecek İyileştirmeler

Performansı artırmak için:
1. **Harf pozisyon bilgisi** eklemek (ilk/son harf, son 2-3 harf)
2. **N-gram özellikleri** (bigram, trigram)
3. **İsim uzunluğu** bilgisi
4. **Sesli/sessiz harf oranı**
5. **Harf çiftleri** (bigram) kullanımı

## 📝 Lisans

Bu proje eğitim amaçlıdır.

## 👤 Yazar

Multinomial Naive Bayes algoritması Cornell Üniversitesi formüllerine göre implement edilmiştir.

---

**Not:** Model %71 doğruluk oranına sahiptir. Bu, Multinomial Naive Bayes'in sadece harf sayılarını kullanması ve harf sırası/pozisyon bilgisi kullanmaması nedeniyle beklenen bir sonuçtur.


