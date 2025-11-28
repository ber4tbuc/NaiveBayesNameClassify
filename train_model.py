"""
Model eğitimi - Cornell formüllerine göre Multinomial Naive Bayes
https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html
"""
import pickle
import numpy as np
from data import erkek_isimleri, kiz_isimleri
from multinomial_naive_bayes import MultinomialNaiveBayes

def isim_harf_sayilari(isim):
    """
    İsmi harf sayı vektörüne dönüştürür (29 boyutlu vektör)
    
    Türkçe alfabede 29 harf: A, B, C, Ç, D, E, F, G, Ğ, H, I, İ, J, K, L, M, N, O, Ö, P, R, S, Ş, T, U, Ü, V, Y, Z
    Örnek: "ŞEYMA" -> [A:1, B:0, ..., Ş:1, ..., M:1, ...]
    
    Returns:
    harf_sayilari: (29,) numpy array - her harf için sayı
    """
    isim = isim.upper().strip()
    
    # Türkçe alfabe sırası: A(0), B(1), C(2), Ç(3), D(4), E(5), F(6), G(7), Ğ(8), H(9), 
    # I(10), İ(11), J(12), K(13), L(14), M(15), N(16), O(17), Ö(18), P(19), R(20), 
    # S(21), Ş(22), T(23), U(24), Ü(25), V(26), Y(27), Z(28)
    harf_sayilari = np.zeros(29, dtype=int)
    
    # Türkçe harf mapping (alfabetik sıraya göre)
    turkce_harf_map = {
        'A': 0, 'B': 1, 'C': 2, 'Ç': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'Ğ': 8, 'H': 9,
        'I': 10, 'İ': 11, 'J': 12, 'K': 13, 'L': 14, 'M': 15, 'N': 16, 'O': 17, 'Ö': 18, 'P': 19,
        'R': 20, 'S': 21, 'Ş': 22, 'T': 23, 'U': 24, 'Ü': 25, 'V': 26, 'Y': 27, 'Z': 28
    }
    
    for harf in isim:
        if harf in turkce_harf_map:
            index = turkce_harf_map[harf]
            harf_sayilari[index] += 1
    
    return harf_sayilari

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
    X.append(isim_harf_sayilari(isim))
    y.append(0)

# Kız isimlerini ekle (1 = Kız)
for isim in kiz_unique:
    X.append(isim_harf_sayilari(isim))
    y.append(1)

X = np.array(X)
y = np.array(y)

print(f"\nToplam veri: {len(X)}")
print(f"Ozellik sayisi (harf sayisi): {X.shape[1]} (Türkçe alfabede 29 harf)")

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
