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

Multinomial Naive Bayes, **genişletilmiş özellik vektörü** kullanarak çalışır. Her isim için **26,162 boyutlu** bir vektör oluşturulur. Bu vektör şu özellikleri içerir:

1. **Harf sayıları (29 boyut)** - Her harfin kaç kere geçtiği
2. **İlk harf one-hot (29 boyut)** - İlk harf hangisi
3. **Son harf one-hot (29 boyut)** - Son harf hangisi
4. **İlk 2 harf bigram (841 boyut)** - İlk 2 harfin kombinasyonu
5. **Son 2 harf bigram (841 boyut)** - Son 2 harfin kombinasyonu
6. **Son 3 harf trigram (24,389 boyut)** - Son 3 harfin kombinasyonu
7. **İsim uzunluğu (1 boyut)** - Normalize edilmiş uzunluk
8. **Sesli harf sayısı (1 boyut)**
9. **Sessiz harf sayısı (1 boyut)**
10. **Sesli/sessiz oranı (1 boyut)**

**Örnek:**
- "AHMET" → [Harf sayıları: A:1, H:1, M:1, E:1, T:1, ...] + [İlk harf: A] + [Son harf: T] + [Bigram: AH, ...] + [Trigram: HME, MET] + [Uzunluk: 0.25] + [Sesli: 2] + [Sessiz: 3] + [Oran: 0.4]

Model, erkek ve kız isimlerinde bu özelliklerin **dağılımını** öğrenir ve tahmin yapar.

### Bayes'e Göre Özellik Öğrenme

Multinomial Naive Bayes'de:
- Her özellik (α) için, o özelliğin **erkek isimlerinde** ve **kız isimlerinde** kaç kere geçtiğini sayarız
- Bu sayılar, o özelliğin olasılığını (θ_αc) hesaplamak için kullanılır
- Örneğin: 
  - "A" harfi erkek isimlerinde 500 kere, kız isimlerinde 400 kere geçiyorsa, model bunu öğrenir
  - Son harf "A" olan isimler erkek isimlerinde 100 kere, kız isimlerinde 300 kere geçiyorsa, model bunu öğrenir
  - "ET" bigram'ı erkek isimlerinde 200 kere, kız isimlerinde 50 kere geçiyorsa, model bunu öğrenir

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
- `d`: Vocabulary size (26,162 - Toplam özellik sayısı)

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
2. Her ismi 26,162 boyutlu genişletilmiş özellik vektörüne dönüştürür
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

- **Genel Doğruluk:** %86.88
- **Erkek İsimleri Doğruluğu:** %94.81 (73/77)
- **Kız İsimleri Doğruluğu:** %79.52 (66/83)

### Performans Analizi

Model, **genişletilmiş özellik seti** sayesinde %70'ten %86.88'e çıktı:

**İyileştirmeler:**
- ✅ Harf pozisyon bilgisi eklendi (ilk/son harf)
- ✅ N-gram özellikleri eklendi (bigram, trigram)
- ✅ İsim uzunluğu bilgisi eklendi
- ✅ Sesli/sessiz harf istatistikleri eklendi

**Gözlemler:**
- Erkek isimlerinde çok yüksek doğruluk (%94.81)
- Kız isimlerinde daha fazla hata var (%79.52)
- Bazı kız isimleri (Ebru, Hilal, Karya, vb.) erkek olarak tahmin ediliyor
- Bazı erkek isimleri (Gürbüz, Evren, vb.) kız olarak tahmin ediliyor

## ⚠️ Sınırlamalar ve %86.88 Doğruluk Nedenleri

### 1. ✅ Çözüldü: Harf Pozisyon Bilgisi Eklendi

**Önceki Problem:**
- "AHMET" ve "TEMHA" aynı harf sayılarına sahipti; model bunları ayırt edemiyordu

**Çözüm:**
- İlk harf, son harf, bigram ve trigram özellikleri eklendi
- Artık "AHMET" ve "TEMHA" farklı özellik vektörlerine sahip

### 2. Naive Bayes Varsayımı (Hala Mevcut)

**Problem:**
- Her özelliğin bağımsız olduğu varsayılıyor
- Gerçekte özellikler birbirine bağlı (örneğin son harf "A" ise, bigram "TA" olabilir)

**Etkisi:**
- Model, özellikler arasındaki karmaşık bağımlılıkları öğrenemez
- Bu, tahmin doğruluğunu %90'ın üzerine çıkarmayı zorlaştırır

### 3. ✅ Çözüldü: Pozisyon Bilgisi Eklendi

**Önceki Problem:**
- Son harf, ilk harf, son 2-3 harf gibi bilgiler kullanılmıyordu

**Çözüm:**
- İlk harf, son harf, bigram ve trigram özellikleri eklendi
- Model artık pozisyon bilgisini kullanıyor

### 4. Unisex/Benzer İsimler (Hala Sorun)

**Problem:**
- Bazı isimler hem erkek hem kız için kullanılabiliyor
- Bazı isimlerin özellik dağılımları çok benzer

**Örnek Yanlış Tahminler:**
- "Ebru" → Kız ama Erkek tahmin edilmiş
- "Hilal" → Kız ama Erkek tahmin edilmiş
- "Gürbüz" → Erkek ama Kız tahmin edilmiş
- "Evren" → Erkek ama Kız tahmin edilmiş

Bu isimlerin özellik dağılımları belirsiz olduğu için model yanlış tahmin yapıyor.

### 5. Kız İsimlerinde Daha Fazla Hata

**Gözlem:**
- Erkek isimleri: %94.81 doğruluk
- Kız isimleri: %79.52 doğruluk

**Olası Nedenler:**
- Kız isimlerinde daha fazla çeşitlilik olabilir
- Bazı kız isimleri erkek isimlerine benzer özellik dağılımına sahip
- Veri setinde kız isimlerinin özellik dağılımı daha geniş olabilir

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

1. **Multinomial Naive Bayes:** Özellik sayılarını kullanarak sınıflandırma
2. **Laplace Smoothing:** Sıfır olasılık problemini çözme
3. **Log Space Hesaplama:** Sayısal kararlılık için log olasılıkları kullanma
4. **Türkçe Karakter İşleme:** 29 harfli Türkçe alfabeyi doğru şekilde kullanma
5. **Feature Engineering:** Pozisyon bilgisi, n-gram ve istatistiksel özelliklerin önemi
6. **Özellik Mühendisliği:** Doğru özelliklerin seçilmesi model performansını önemli ölçüde artırır

## 🔮 Gelecek İyileştirmeler

Performansı %90'ın üzerine çıkarmak için:
1. ✅ **Harf pozisyon bilgisi** eklendi (ilk/son harf, son 2-3 harf)
2. ✅ **N-gram özellikleri** eklendi (bigram, trigram)
3. ✅ **İsim uzunluğu** bilgisi eklendi
4. ✅ **Sesli/sessiz harf oranı** eklendi
5. 🔄 **Daha fazla veri** eklemek (özellikle kız isimleri)
6. 🔄 **Farklı model parametreleri** denemek (alpha değeri, vb.)
7. 🔄 **Ortadaki harf pozisyonları** eklemek
8. 🔄 **Belirli suffix pattern'leri** eklemek (örn: -a, -e, -i ile biten isimler)

## 📝 Lisans

Bu proje eğitim amaçlıdır.

## 👤 Yazar

Multinomial Naive Bayes algoritması Cornell Üniversitesi formüllerine göre implement edilmiştir.

---



**Teknolojiler:** Python, NumPy, Pickle  
**Özellik Mühendisliği:** 26,162 boyutlu vektör (harf sayıları, pozisyon, n-gram, uzunluk, sesli/sessiz)  
**Veri Seti:** 800 isim (400 erkek, 400 kız)  
**Performans:** %86.88 doğruluk oranı  
**Teknikler:** Laplace smoothing, log-space hesaplama, feature engineering, train-test split

---

**Not:** Model %86.88 doğruluk oranına sahiptir. Genişletilmiş özellik seti (pozisyon bilgisi, n-gram, uzunluk, sesli/sessiz oranı) sayesinde performans %70'ten %86.88'e çıkmıştır. %90'ın üzerine çıkmak için daha fazla veri veya farklı model yaklaşımları gerekebilir.




