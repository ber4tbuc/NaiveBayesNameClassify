"""
Tahmin yapma - Multinomial Naive Bayes
"""
import pickle
import numpy as np

from multinomial_naive_bayes import MultinomialNaiveBayes

def isim_ozellikleri(isim):
    """
    İsmi genişletilmiş özellik vektörüne dönüştürür (train_model.py ile aynı)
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
    
    # 6. Son 3 harf trigram (29*29*29 = 24389 boyut)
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

def tahmin_et(isim):
    """
    İsmin erkek mi kız mı olduğunu tahmin eder
    """
    try:
        # Modeli yükle
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # İsmi özellik vektörüne dönüştür
        ozellik_vektoru = isim_ozellikleri(isim)
        X = np.array([ozellik_vektoru])
        
        # Tahmin yap
        tahmin = model.predict(X)[0]
        olasilik = model.predict_proba(X)[0]
        
        if tahmin == 0:
            cinsiyet = "ERKEK"
            olasilik_yuzde = olasilik[0] * 100
        else:
            cinsiyet = "KIZ"
            olasilik_yuzde = olasilik[1] * 100
        
        return cinsiyet, olasilik_yuzde
    
    except FileNotFoundError:
        return None, None
    except Exception as e:
        return None, None

if __name__ == "__main__":
    print("=" * 50)
    print("Turkce Isim Cinsiyet Tahmin Sistemi")
    print("Multinomial Naive Bayes (Cornell formulleri)")
    print("=" * 50)
    print("\nModel yukleniyor...")
    
    # Model dosyasının varlığını kontrol et
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("Model basariyla yuklendi!\n")
    except FileNotFoundError:
        print("HATA: 'model.pkl' dosyasi bulunamadi!")
        print("Lutfen once 'python train_model.py' komutunu calistirin.")
        exit(1)
    
    print("Isim yazin (cikmak icin 'q' veya 'quit' yazin):")
    print("-" * 50)
    
    while True:
        try:
            isim = input("\nIsim: ").strip()
            
            if isim.lower() in ['q', 'quit', 'exit', 'cik']:
                print("\nGorusmek uzere!")
                break
            
            if not isim:
                print("Lutfen gecerli bir isim girin!")
                continue
            
            cinsiyet, olasilik = tahmin_et(isim)
            
            if cinsiyet:
                print(f"\n{'='*50}")
                print(f"Isim: {isim.upper()}")
                print(f"Tahmin: {cinsiyet}")
                print(f"Guven: %{olasilik:.1f}")
                print(f"{'='*50}")
            else:
                print("Bir hata olustu!")
        
        except KeyboardInterrupt:
            print("\n\nGorusmek uzere!")
            break
        except Exception as e:
            print(f"Hata: {e}")
