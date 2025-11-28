"""
Gaussian Naive Bayes - Cornell Üniversitesi formüllerine göre
https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/lecturenote05.html
"""
import math
import numpy as np

class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes Classifier
    Her özellik için Gaussian (Normal) dağılım varsayar
    """
    
    def __init__(self):
        self.classes_ = None
        self.class_priors_ = {}  # P(y) - her sınıfın önsel olasılığı
        self.means_ = {}  # μ_αc - her sınıf ve özellik için ortalama
        self.variances_ = {}  # σ²_αc - her sınıf ve özellik için varyans
        self.n_features_ = None
        
    def fit(self, X, y):
        """
        Modeli eğitir
        
        Parameters:
        X: özellik matrisi (n_samples, n_features)
        y: etiketler (n_samples,)
        
        Formüller (Cornell):
        μ_αc = (1/n_c) * Σ I(y_i = c) * x_iα
        σ²_αc = (1/n_c) * Σ I(y_i = c) * (x_iα - μ_αc)²
        P(y=c) = n_c / n
        """
        X = np.array(X)
        y = np.array(y)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        n_samples = X.shape[0]
        
        # Her sınıf için istatistikleri hesapla
        for c in self.classes_:
            # Bu sınıfa ait örnekleri al
            X_c = X[y == c]
            n_c = len(X_c)
            
            # Önsel olasılık: P(y=c) = n_c / n
            self.class_priors_[c] = n_c / n_samples
            
            # Her özellik için ortalama hesapla
            # μ_αc = (1/n_c) * Σ I(y_i = c) * x_iα
            self.means_[c] = np.mean(X_c, axis=0)
            
            # Her özellik için varyans hesapla
            # σ²_αc = (1/n_c) * Σ I(y_i = c) * (x_iα - μ_αc)²
            self.variances_[c] = np.var(X_c, axis=0, ddof=0)
            
            # Sıfır varyans durumunu önle (minimum varyans)
            min_variance = 1e-6
            self.variances_[c] = np.where(self.variances_[c] < min_variance, min_variance, self.variances_[c])
    
    def _gaussian_pdf(self, x, mean, variance):
        """
        Gaussian (Normal) olasılık yoğunluk fonksiyonu
        
        Formül (Cornell):
        P(x_α | y=c) = (1/√(2π)σ_αc) * exp(-0.5 * ((x_α - μ_αc)/σ_αc)²)
        """
        std = math.sqrt(variance)
        if std == 0:
            std = 1e-10
        
        coefficient = 1.0 / (std * math.sqrt(2 * math.pi))
        exponent = -0.5 * ((x - mean) / std) ** 2
        return coefficient * math.exp(exponent)
    
    def _predict_single(self, x):
        """
        Tek bir örnek için tahmin yapar
        
        Formül (Cornell):
        argmax_y P(y | x) = argmax_y [log(P(y)) + Σ log(P(x_α | y))]
        """
        posteriors = {}
        
        # Her sınıf için posterior olasılığı hesapla
        for c in self.classes_:
            # Log olasılık kullanarak sayısal kararlılık
            # log(P(y|x)) = log(P(y)) + Σ log(P(x_α|y)) - log(P(x))
            # P(x) tüm sınıflar için aynı olduğu için ihmal edilebilir
            
            # Önsel olasılık: log(P(y=c))
            log_posterior = math.log(self.class_priors_[c] + 1e-10)
            
            # Her özellik için olasılık çarpımı (Naive Bayes varsayımı)
            # log(P(x|y)) = Σ log(P(x_α|y))
            for i in range(self.n_features_):
                likelihood = self._gaussian_pdf(x[i], self.means_[c][i], self.variances_[c][i])
                log_posterior += math.log(likelihood + 1e-10)  # Küçük değer ekle (log(0) hatası önleme)
            
            posteriors[c] = log_posterior
        
        # En yüksek posterior olasılığa sahip sınıfı döndür
        return max(posteriors, key=posteriors.get)
    
    def predict(self, X):
        """
        Tahmin yapar
        X: özellik matrisi (n_samples, n_features)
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
        X: özellik matrisi (n_samples, n_features)
        """
        X = np.array(X)
        probabilities = []
        
        for x in X:
            log_posteriors = {}
            
            # Her sınıf için log posterior olasılığı hesapla
            for c in self.classes_:
                log_posterior = math.log(self.class_priors_[c] + 1e-10)
                
                for i in range(self.n_features_):
                    likelihood = self._gaussian_pdf(x[i], self.means_[c][i], self.variances_[c][i])
                    log_posterior += math.log(likelihood + 1e-10)
                
                log_posteriors[c] = log_posterior
            
            # Log olasılıkları normal olasılıklara dönüştür
            # Log-sum-exp trick kullanarak sayısal kararlılık
            max_log = max(log_posteriors.values())
            exp_posteriors = {c: math.exp(p - max_log) for c, p in log_posteriors.items()}
            total = sum(exp_posteriors.values())
            
            # Normalize et
            probs = [exp_posteriors.get(c, 0) / total for c in self.classes_]
            probabilities.append(probs)
        
        return np.array(probabilities)









