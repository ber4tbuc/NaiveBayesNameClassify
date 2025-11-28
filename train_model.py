"""
Model eğitimi - Cornell formüllerine göre Multinomial Naive Bayes
https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html
"""
import pickle
import numpy as np
from data import erkek_isimleri, kiz_isimleri
from multinomial_naive_bayes import MultinomialNaiveBayes

def isim_ozellikleri(isim):
    """
    İsmi genişletilmiş özellik vektörüne dönüştürür
    
    Özellikler:
    1. Harf sayıları (29 boyut) - her harfin kaç kez geçtiği
    2. İlk harf one-hot (29 boyut) - ilk harf hangisi
    3. Son harf one-hot (29 boyut) - son harf hangisi
    4. Son 2 harf bigram (29*29 = 841 boyut) - son 2 harfin kombinasyonu (sparse, sadece 1 değer 1)
    5. İsim uzunluğu (1 boyut) - normalize edilmiş uzunluk
    6. Sesli harf sayısı (1 boyut)
    7. Sessiz harf sayısı (1 boyut)
    8. Sesli/sessiz oranı (1 boyut)
    
    Toplam: 29 + 29 + 29 + 841 + 841 + 24389 + 4 = 26162 boyut
    
    Returns:
    ozellik_vektoru: (26162,) numpy array
    """
    isim = isim.upper().strip()
    
    if len(isim) == 0:
        return np.zeros(29 + 29 + 29 + 841 + 841 + 24389 + 4, dtype=float)
    
    # Türkçe harf mapping
    turkce_harf_map = {
        'A': 0, 'B': 1, 'C': 2, 'Ç': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'Ğ': 8, 'H': 9,
        'I': 10, 'İ': 11, 'J': 12, 'K': 13, 'L': 14, 'M': 15, 'N': 16, 'O': 17, 'Ö': 18, 'P': 19,
        'R': 20, 'S': 21, 'Ş': 22, 'T': 23, 'U': 24, 'Ü': 25, 'V': 26, 'Y': 27, 'Z': 28
    }
    
    # Sesli harfler
    sesli_harfler = {'A', 'E', 'I', 'İ', 'O', 'Ö', 'U', 'Ü'}
    
    # 1. Harf sayıları (29 boyut)
    harf_sayilari = np.zeros(29, dtype=float)
    sesli_sayisi = 0
    sessiz_sayisi = 0
    
    for harf in isim:
        if harf in turkce_harf_map:
            index = turkce_harf_map[harf]
            harf_sayilari[index] += 1
            if harf in sesli_harfler:
                sesli_sayisi += 1
            else:
                sessiz_sayisi += 1
    
    # 2. İlk harf one-hot (29 boyut)
    ilk_harf = np.zeros(29, dtype=float)
    if isim[0] in turkce_harf_map:
        ilk_harf[turkce_harf_map[isim[0]]] = 1.0
    
    # 3. Son harf one-hot (29 boyut)
    son_harf = np.zeros(29, dtype=float)
    if isim[-1] in turkce_harf_map:
        son_harf[turkce_harf_map[isim[-1]]] = 1.0
    
    # 4. İlk 2 harf bigram (29*29 = 841 boyut)
    ilk_2_harf = np.zeros(29*29, dtype=float)
    if len(isim) >= 2:
        harf1 = isim[0] if isim[0] in turkce_harf_map else None
        harf2 = isim[1] if isim[1] in turkce_harf_map else None
        if harf1 is not None and harf2 is not None:
            bigram_index = turkce_harf_map[harf1] * 29 + turkce_harf_map[harf2]
            if bigram_index < len(ilk_2_harf):
                ilk_2_harf[bigram_index] = 1.0
    
    # 5. Son 2 harf bigram (29*29 = 841 boyut)
    son_2_harf = np.zeros(29*29, dtype=float)
    if len(isim) >= 2:
        harf1 = isim[-2] if isim[-2] in turkce_harf_map else None
        harf2 = isim[-1] if isim[-1] in turkce_harf_map else None
        if harf1 is not None and harf2 is not None:
            bigram_index = turkce_harf_map[harf1] * 29 + turkce_harf_map[harf2]
            if bigram_index < len(son_2_harf):
                son_2_harf[bigram_index] = 1.0
    
    # 6. Son 3 harf trigram (29*29*29 = 24389 boyut - çok büyük, sadece son 3 harfi encode edelim)
    # Son 3 harf için: (son-2 harf) * 29^2 + (son-1 harf) * 29 + (son harf)
    son_3_harf = np.zeros(29*29*29, dtype=float)
    if len(isim) >= 3:
        harf1 = isim[-3] if isim[-3] in turkce_harf_map else None
        harf2 = isim[-2] if isim[-2] in turkce_harf_map else None
        harf3 = isim[-1] if isim[-1] in turkce_harf_map else None
        if harf1 is not None and harf2 is not None and harf3 is not None:
            trigram_index = turkce_harf_map[harf1] * 29 * 29 + turkce_harf_map[harf2] * 29 + turkce_harf_map[harf3]
            if trigram_index < len(son_3_harf):
                son_3_harf[trigram_index] = 1.0
    
    # 7. İsim uzunluğu (normalize: 0-1 arası, max 20 harf varsayımı)
    uzunluk = min(len(isim) / 20.0, 1.0)
    
    # 8-10. Sesli/sessiz istatistikleri
    toplam_harf = sesli_sayisi + sessiz_sayisi
    sesli_orani = sesli_sayisi / max(toplam_harf, 1)
    
    # Tüm özellikleri birleştir
    ozellik_vektoru = np.concatenate([
        harf_sayilari,      # 29
        ilk_harf,           # 29
        son_harf,           # 29
        ilk_2_harf,         # 841
        son_2_harf,         # 841
        son_3_harf,         # 24389
        [uzunluk],          # 1
        [sesli_sayisi],     # 1
        [sessiz_sayisi],    # 1
        [sesli_orani]       # 1
    ])
    
    return ozellik_vektoru

# Veri setini hazırla
print("=" * 60)
print("MODEL EGITIMI - Multinomial Naive Bayes")
print("Cornell Universitesi formullerine gore")
print("=" * 60)

# Veri setini dengele (400'er isim için)
erkek_unique = sorted(list(set(erkek_isimleri)))[:400]
kiz_unique = sorted(list(set(kiz_isimleri)))[:400]

print(f"\nErkek ismi: {len(erkek_unique)}")
print(f"Kiz ismi: {len(kiz_unique)}")

X = []
y = []

# Erkek isimlerini ekle (0 = Erkek)
for isim in erkek_unique:
    X.append(isim_ozellikleri(isim))
    y.append(0)

# Kız isimlerini ekle (1 = Kız)
for isim in kiz_unique:
    X.append(isim_ozellikleri(isim))
    y.append(1)

X = np.array(X)
y = np.array(y)

print(f"\nToplam veri: {len(X)}")
print(f"Ozellik sayisi: {X.shape[1]} (Harf sayıları + pozisyon + n-gram + uzunluk + sesli/sessiz)")

# Train/Test split
np.random.seed(1)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_indices = indices[:split]
test_indices = indices[split:]

X_train = X[train_indices]
y_train = y[train_indices]
X_test = X[test_indices]
y_test = y[test_indices]

print(f"\nEgitim seti: {len(X_train)} ornek")
print(f"Test seti: {len(X_test)} ornek")

# Modeli eğit
print("\nModel egitiliyor...")
print("Multinomial Naive Bayes (Laplace smoothing ile)...")
model = MultinomialNaiveBayes(alpha=1.0)
model.fit(X_train, y_train)

# Test seti üzerinde tahmin
print("Test seti uzerinde tahmin yapiliyor...")
y_pred = model.predict(X_test)
accuracy = np.mean(y_pred == y_test) * 100

print(f"\n{'='*60}")
print(f"TEST SONUCLARI")
print(f"{'='*60}")
print(f"Genel Dogruluk: %{accuracy:.2f}")

# Detaylı istatistikler
erkek_test = np.sum(y_test == 0)
kiz_test = np.sum(y_test == 1)
erkek_dogru = np.sum((y_test == 0) & (y_pred == 0))
kiz_dogru = np.sum((y_test == 1) & (y_pred == 1))

print(f"\nDetayli Istatistikler:")
print(f"  - Test setinde erkek ismi: {erkek_test}")
print(f"  - Test setinde kiz ismi: {kiz_test}")
print(f"  - Dogru tahmin edilen erkek: {erkek_dogru}/{erkek_test} (%{erkek_dogru/erkek_test*100:.2f})")
print(f"  - Dogru tahmin edilen kiz: {kiz_dogru}/{kiz_test} (%{kiz_dogru/kiz_test*100:.2f})")

# Yanlış tahminleri göster
yanlis_indices = np.where(y_pred != y_test)[0]
if len(yanlis_indices) > 0:
    print(f"\nYanlis Tahminler (ilk 20):")
    erkek_list = list(erkek_unique)
    kiz_list = list(kiz_unique)
    for i in yanlis_indices[:20]:
        isim_index = test_indices[i]
        if isim_index < len(erkek_unique):
            isim = erkek_list[isim_index]
            gercek = "ERKEK"
        else:
            isim = kiz_list[isim_index - len(erkek_unique)]
            gercek = "KIZ"
        tahmin = "ERKEK" if y_pred[i] == 0 else "KIZ"
        print(f"  - {isim}: Gercek={gercek}, Tahmin={tahmin}")

# Modeli kaydet
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print(f"\n{'='*60}")
print("Model 'model.pkl' dosyasina kaydedildi!")
print(f"{'='*60}")
