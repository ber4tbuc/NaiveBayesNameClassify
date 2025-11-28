"""
Tahmin yapma - Multinomial Naive Bayes
"""
import pickle
import numpy as np

from multinomial_naive_bayes import MultinomialNaiveBayes

def isim_harf_sayilari(isim):
    """
    İsmi harf sayı vektörüne dönüştürür (29 boyutlu vektör)
    
    Türkçe alfabede 29 harf: A, B, C, Ç, D, E, F, G, Ğ, H, I, İ, J, K, L, M, N, O, Ö, P, R, S, Ş, T, U, Ü, V, Y, Z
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

def tahmin_et(isim):
    """
    İsmin erkek mi kız mı olduğunu tahmin eder
    """
    try:
        # Modeli yükle
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # İsmi harf sayı vektörüne dönüştür
        harf_sayilari = isim_harf_sayilari(isim)
        X = np.array([harf_sayilari])
        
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
