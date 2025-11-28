"""
Multinomial Naive Bayes - Cornell Üniversitesi formüllerine göre
https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html

Multinomial Features Case:
P(x|y=c) = (m! / (x1!·x2!·...·xd!)) * ∏α=1^d (θ_αc)^x_α

θ_αc = (∑ni=1 I(yi=c)xiα + l) / (∑ni=1 I(yi=c)mi + l·d)

Prediction:
argmax_c P(y=c|x) ∝ argmax_c π^c * ∏α=1^d θ^αc^x_α
"""
import numpy as np
import math

class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes Classifier
    Her isim için harf sayılarını (counts) kullanır
    """
    
    def __init__(self, alpha=1.0):
        """
        Parameters:
        alpha: Laplace smoothing parametresi (default: 1.0)
        """
        self.alpha = alpha  # l (smoothing parametresi)
        self.classes_ = None
        self.class_priors_ = {}  # π^c = P(y=c)
        self.feature_probs_ = {}  # θ_αc = P(harf_α | y=c)
        # Türkçe alfabede 29 harf: A, B, C, Ç, D, E, F, G, Ğ, H, I, İ, J, K, L, M, N, O, Ö, P, R, S, Ş, T, U, Ü, V, Y, Z
        self.vocab_size_ = 29  # Türkçe alfabedeki 29 harf
        
    def fit(self, X, y):
        """
        Modeli eğitir
        
        Parameters:
        X: harf sayı matrisi (n_samples, 29) - her satır bir isim, her sütun bir harf (Türkçe alfabede 29 harf)
        y: etiketler (n_samples,) - 0=Erkek, 1=Kız
        
        Formüller (Cornell):
        π^c = n_c / n  (önsel olasılık)
        θ_αc = (∑ni=1 I(yi=c)xiα + l) / (∑ni=1 I(yi=c)mi + l·d)
        """
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        
        # Her sınıf için istatistikleri hesapla
        for c in self.classes_:
            # Bu sınıfa ait örnekleri al
            X_c = X[y == c]
            n_c = len(X_c)
            
            # Önsel olasılık: π^c = P(y=c) = n_c / n
            self.class_priors_[c] = n_c / n_samples
            
            # Her harf için toplam sayı: ∑ni=1 I(yi=c)xiα
            # X_c.shape = (n_c, 29) - her satır bir isim, her sütun bir harf sayısı
            total_letter_counts = np.sum(X_c, axis=0)  # Her harf için toplam (29,)
            
            # Her ismin toplam harf sayısı: mi (her isim için)
            total_chars_per_name = np.sum(X_c, axis=1)  # (n_c,)
            total_chars_all = np.sum(total_chars_per_name)  # ∑ni=1 I(yi=c)mi
            
            # θ_αc = (∑ni=1 I(yi=c)xiα + l) / (∑ni=1 I(yi=c)mi + l·d)
            # Her harf için olasılık hesapla
            numerator = total_letter_counts + self.alpha  # ∑xiα + l
            denominator = total_chars_all + self.alpha * self.vocab_size_  # ∑mi + l·d
            
            # Olasılıkları kaydet (log space'de çalışmak için)
            self.feature_probs_[c] = numerator / denominator  # (29,)
            
            # Sıfır olasılığı önle (çok küçük değer ekle)
            self.feature_probs_[c] = np.where(
                self.feature_probs_[c] == 0, 
                1e-10, 
                self.feature_probs_[c]
            )
    
    def _predict_single(self, x):
        """
        Tek bir örnek için tahmin yapar
        
        Formül (Cornell):
        argmax_c P(y=c|x) ∝ argmax_c π^c * ∏α=1^d θ^αc^x_α
        
        Log space'de:
        argmax_c log(P(y=c|x)) = argmax_c [log(π^c) + ∑α=1^d x_α * log(θ_αc)]
        """
        log_posteriors = {}
        
        # Her sınıf için log posterior olasılığı hesapla
        for c in self.classes_:
            # Log önsel olasılık: log(π^c)
            log_posterior = math.log(self.class_priors_[c] + 1e-10)
            
            # Her harf için log likelihood ekle
            # ∑α=1^d x_α * log(θ_αc)
            for alpha in range(self.vocab_size_):
                if x[alpha] > 0:  # Eğer bu harf isimde varsa
                    log_posterior += x[alpha] * math.log(self.feature_probs_[c][alpha] + 1e-10)
            
            log_posteriors[c] = log_posterior
        
        # En yüksek log posterior olasılığa sahip sınıfı döndür
        return max(log_posteriors, key=log_posteriors.get)
    
    def predict(self, X):
        """
        Tahmin yapar
        X: harf sayı matrisi (n_samples, 29)
        """
        X = np.array(X)
        predictions = []
        
        for x in X:
            pred = self._predict_single(x)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_proba(self, X):
        """
        Sınıf olasılıklarını döndürür
        X: harf sayı matrisi (n_samples, 29)
        """
        X = np.array(X)
        probabilities = []
        
        for x in X:
            log_posteriors = {}
            
            # Her sınıf için log posterior olasılığı hesapla
            for c in self.classes_:
                log_posterior = math.log(self.class_priors_[c] + 1e-10)
                
                for alpha in range(self.vocab_size_):
                    if x[alpha] > 0:
                        log_posterior += x[alpha] * math.log(self.feature_probs_[c][alpha] + 1e-10)
                
                log_posteriors[c] = log_posterior
            
            # Log olasılıkları normal olasılıklara dönüştür (log-sum-exp trick)
            max_log = max(log_posteriors.values())
            exp_posteriors = {c: math.exp(p - max_log) for c, p in log_posteriors.items()}
            total = sum(exp_posteriors.values())
            
            # Normalize et
            probs = [exp_posteriors.get(c, 0) / total for c in self.classes_]
            probabilities.append(probs)
        
        return np.array(probabilities)

