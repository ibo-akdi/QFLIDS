"""
=============================================================================
ADIM 3: Veri Ön İşleme ve Kuantum Devre Kodu (PennyLane)
=============================================================================
Proje: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM
Yazar: [Tez Sahibi]

Bağımlılıklar:
  pip install pennylane scikit-learn numpy pandas tqdm

Bu dosya şunları içerir:
  1. CICIoT2023 veri seti simülatörü (veya gerçek veri yükleyici)
  2. RobustScaler + PCA boyut indirgeme (105 → 4 boyut)
  3. 4-qubitlik IQP Ansatz Quantum Kernel Devresi (PennyLane)
  4. Quantum Kernel Matrisi hesaplama fonksiyonu
  5. QSVM (Cost-Sensitive) sınıflandırma ve test
=============================================================================
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from tqdm import tqdm

import pennylane as qml
from pennylane import numpy as qnp

from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, f1_score, recall_score,
    confusion_matrix, accuracy_score
)
from sklearn.datasets import make_classification

# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 1: Veri Seti Simülatörü / Yükleyici
# ─────────────────────────────────────────────────────────────────────────────

def simulate_ciciot2023(
    n_samples: int = 500,
    n_features: int = 105,
    n_attack_classes: int = 7,
    imbalance_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    CICIoT2023 veri setini simüle eden rastgele veri üretici.

    Gerçek CICIoT2023 için bu fonksiyon yerine:
        df = pd.read_csv("CICIoT2023.csv")
        X = df.drop(columns=["label"]).values
        y = df["label"].values

    kullanabilirsiniz.

    Args:
        n_samples: Toplam örnek sayısı
        n_features: Öznitelik sayısı (CICIoT2023'de ~105)
        n_attack_classes: Saldırı sınıfı sayısı (binary: 1 saldırı)
        imbalance_ratio: Saldırı örneklerinin oranı (gerçek IoT'da ~%15)
        random_state: Tekrar üretilebilirlik

    Returns:
        X: Özellik matrisi [n_samples, n_features]
        y: Etiket vektörü (0=Normal, 1=Saldırı)
    """
    rng = np.random.default_rng(random_state)

    n_attack = int(n_samples * imbalance_ratio)
    n_normal = n_samples - n_attack

    # Normal trafik: Düşük port, belirli protocol, kısa paket boyutu
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, n_features))
    X_normal[:, 0] = rng.integers(1024, 49151, n_normal)  # src_port
    X_normal[:, 1] = rng.integers(80, 8080, n_normal)     # dst_port
    X_normal[:, 2] = rng.normal(500, 100, n_normal)       # pkt_length_mean
    y_normal = np.zeros(n_normal, dtype=int)

    # Saldırı trafiği: Anormal paket örüntüleri
    X_attack = rng.normal(loc=2.0, scale=1.5, size=(n_attack, n_features))
    X_attack[:, 0] = rng.integers(0, 1024, n_attack)     # privileged ports
    X_attack[:, 1] = rng.integers(0, 1024, n_attack)     # privileged ports
    X_attack[:, 2] = rng.normal(1500, 200, n_attack)     # büyük paketler
    y_attack = np.ones(n_attack, dtype=int)

    X = np.vstack([X_normal, X_attack])
    y = np.concatenate([y_normal, y_attack])

    # Shuffle
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def load_real_ciciot2023(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gerçek CICIoT2023 CSV dosyasını yükler.

    Dataset URL: https://www.unb.ca/cic/datasets/iotdataset-2023.html

    Args:
        filepath: CSV dosyasının yolu

    Returns:
        X: Özellik matrisi
        y: Binary etiket vektörü (0=Benign, 1=Attack)
    """
    df = pd.read_csv(filepath)

    # CICIoT2023'de label sütunu 'label' veya 'Attack_type' olabilir
    label_col = 'label' if 'label' in df.columns else 'Attack_type'

    # Binary etiket dönüşümü
    y = (df[label_col].str.lower() != 'benign').astype(int).values
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number]).values

    # NaN ve inf temizleme
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 2: Veri Ön İşleme Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class IoTDataPreprocessor:
    """
    IoT veri seti için tam ön işleme pipeline.

    Adımlar:
      1. RobustScaler normalizasyon (outlier'lara dayanıklı)
      2. PCA boyut indirgeme (hedef: n_components boyut)
      3. [0, π] aralığına ölçekleme (Angle Encoding için)
    """

    def __init__(
        self,
        n_components: int = 4,
        angle_range: Tuple[float, float] = (0.0, np.pi)
    ) -> None:
        """
        Args:
            n_components: PCA bileşen sayısı (hedef quantum qubit sayısı)
            angle_range: Kuantum encoding için hedef ölçek aralığı
        """
        self.n_components = n_components
        self.angle_range = angle_range

        self.robust_scaler = RobustScaler()
        self.pca = PCA(n_components=n_components, random_state=42)
        self.angle_scaler = MinMaxScaler(feature_range=angle_range)

        self._is_fitted = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Eğitim verisi üzerinde pipeline'ı fit et ve dönüştür.

        Args:
            X: Ham özellik matrisi [N, d]

        Returns:
            X_encoded: Kuantum encoding için hazır matris [N, n_components]
        """
        # Adım 1: RobustScaler
        X_scaled = self.robust_scaler.fit_transform(X)

        # Adım 2: PCA
        X_pca = self.pca.fit_transform(X_scaled)
        explained_var = self.pca.explained_variance_ratio_.sum()
        print(f"[PCA] {self.n_components} bileşenle açıklanan varyans: "
              f"{explained_var:.4f} ({explained_var*100:.1f}%)")

        # Adım 3: [0, π] ölçekleme
        X_encoded = self.angle_scaler.fit_transform(X_pca)

        self._is_fitted = True
        return X_encoded

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Yeni veriyi fit edilmiş pipeline ile dönüştür.

        Args:
            X: Ham özellik matrisi [N, d]

        Returns:
            X_encoded: Kuantum encoding için hazır matris [N, n_components]
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline henüz fit edilmedi. "
                               "Önce fit_transform() çağırın.")
        X_scaled = self.robust_scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        return self.angle_scaler.transform(X_pca)

    def get_pca_info(self) -> dict:
        """PCA bileşen bilgilerini döndürür."""
        return {
            'explained_variance_ratio': self.pca.explained_variance_ratio_.tolist(),
            'total_explained_variance': self.pca.explained_variance_ratio_.sum(),
            'n_components': self.n_components,
            'singular_values': self.pca.singular_values_.tolist()
        }


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 3: PennyLane Quantum Kernel Devresi
# ─────────────────────────────────────────────────────────────────────────────

# Kuantum cihaz tanımı — gürültüsüz simülatör (ADIM 5'te gürültü ekleneceık)
N_QUBITS = 4
dev = qml.device("default.qubit", wires=N_QUBITS)


def angle_encoding_layer(x: np.ndarray) -> None:
    """
    Angle Encoding Katmanı.

    Her özniteliği ilgili qubitin Y-rotasyonuna (RY) kodlar.

    Args:
        x: Özellik vektörü, x ∈ [0, π]^N_QUBITS
    """
    for i in range(N_QUBITS):
        qml.RY(x[i], wires=i)


def iqp_entanglement_layer(x: np.ndarray) -> None:
    """
    IQP (Instantaneous Quantum Polynomial) Entanglement Katmanı.

    Çift-qubit ZZ rotasyonları ekler. Bu rotasyonlar öznitelikler arasındaki
    çapraz korelasyonları (x_i * x_j) kuantum uzayında kodlar.

    Teorik güç: Bu devreler klasik bilgisayarlarla verimli simüle edilemez.

    Args:
        x: Özellik vektörü, x ∈ [0, π]^N_QUBITS
    """
    # Komşu qubit çiftleri arasında ZZ etkileşimi
    for i in range(N_QUBITS - 1):
        # RZZ(θ) = exp(-i·θ·Z⊗Z/2) — IQP çapraz terimi
        qml.IsingZZ(x[i] * x[i + 1], wires=[i, i + 1])

    # Döngüsel son bağlantı (ring topology)
    qml.IsingZZ(x[N_QUBITS - 1] * x[0], wires=[N_QUBITS - 1, 0])


@qml.qnode(dev)
def quantum_feature_map_circuit(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """
    Fidelity Quantum Kernel Devresi.

    Formül:
        K(x1, x2) = |<0^n| U^dag(x1) U(x2) |0^n>|^2

    Kritik: U = RY · IQP ise U^dag = IQP^dag · RY^dag (ters sira!)

    Args:
        x1: Birinci ozellik vektoru [N_QUBITS]
        x2: Ikinci ozellik vektoru [N_QUBITS]

    Returns:
        Olcum olasiliklari — probs[0] = K(x1,x2)
    """
    # ── U(x2): feature encoding devresini uygula ──
    # Katman 1
    angle_encoding_layer(x2)
    iqp_entanglement_layer(x2)
    # Katman 2 (daha fazla expressibility icin)
    angle_encoding_layer(x2)
    iqp_entanglement_layer(x2)

    # ── U^dag(x1): TERS SIRADA adjoint ──
    # U = A1 * B1 * A2 * B2  =>  U^dag = B2^dag * A2^dag * B1^dag * A1^dag
    qml.adjoint(iqp_entanglement_layer)(x1)   # B2^dag
    qml.adjoint(angle_encoding_layer)(x1)     # A2^dag
    qml.adjoint(iqp_entanglement_layer)(x1)   # B1^dag
    qml.adjoint(angle_encoding_layer)(x1)     # A1^dag

    # |0...0> olasiliklarini olc
    return qml.probs(wires=range(N_QUBITS))


def compute_kernel_entry(x1: np.ndarray, x2: np.ndarray) -> float:
    """
    İki vektör arasındaki quantum kernel değerini hesaplar.

    K(x1, x2) = P(|0...0⟩) = probs[0] — devre çıktısının ilk elemanı.

    Args:
        x1, x2: Özellik vektörleri [N_QUBITS]

    Returns:
        kernel değeri ∈ [0, 1]
    """
    probs = quantum_feature_map_circuit(x1, x2)
    # probs[0] = P(|0000⟩) = fidelity = kernel değeri
    return float(probs[0])


def compute_kernel_matrix(
    X1: np.ndarray,
    X2: Optional[np.ndarray] = None,
    show_progress: bool = True
) -> np.ndarray:
    """
    Quantum Kernel Matrisini hesaplar: K[i,j] = K_Q(X1[i], X2[j])

    NOT: N örnekli veri için O(N²) hesaplama gerekir.
    Büyük veri setleri için örnekleme (subsampling) önerilir.

    Args:
        X1: Birinci özellik matrisi [N1, n_qubits]
        X2: İkinci özellik matrisi [N2, n_qubits] (None ise X1 kullanılır)
        show_progress: tqdm ilerleme çubuğu göster

    Returns:
        K: Kernel matrisi [N1, N2]
    """
    if X2 is None:
        X2 = X1
        symmetric = True
    else:
        symmetric = False

    N1, N2 = len(X1), len(X2)
    K = np.zeros((N1, N2))

    total = N1 * N2 if not symmetric else N1 * (N1 + 1) // 2
    pairs = []

    if symmetric:
        for i in range(N1):
            for j in range(i, N2):
                pairs.append((i, j))
    else:
        for i in range(N1):
            for j in range(N2):
                pairs.append((i, j))

    iterator = tqdm(pairs, desc="Quantum Kernel", total=len(pairs)) \
               if show_progress else pairs

    for (i, j) in iterator:
        k_val = compute_kernel_entry(X1[i], X2[j])
        K[i, j] = k_val
        if symmetric and i != j:
            K[j, i] = k_val

    return K


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 4: QSVM Sınıflandırıcı (Cost-Sensitive)
# ─────────────────────────────────────────────────────────────────────────────

class QuantumKernelSVM:
    """
    Quantum Kernel Support Vector Machine.

    Özellikler:
      - Önceden hesaplanmış quantum kernel matrisi kullanır
      - class_weight='balanced' ile sınıf dengesizliğine karşı dayanıklı
      - Scikit-learn SVC API ile uyumlu
    """

    def __init__(
        self,
        C: float = 1.0,
        class_weight: str = 'balanced'
    ) -> None:
        """
        Args:
            C: SVM regularization parametresi
            class_weight: 'balanced' → azınlık sınıfına otomatik ağırlık
        """
        self.C = C
        self.class_weight = class_weight
        # 'precomputed' kernel — kernel matrisini doğrudan kullanır
        self.svm = SVC(
            kernel='precomputed',
            C=self.C,
            class_weight=self.class_weight,
            random_state=42,
            probability=True  # ROC-AUC için gerekli
        )

    def fit(self, K_train: np.ndarray, y_train: np.ndarray) -> 'QuantumKernelSVM':
        """
        QSVM'yi eğitim kernel matrisi üzerinde eğit.

        Args:
            K_train: Eğitim kernel matrisi [N_train, N_train]
            y_train: Eğitim etiketleri [N_train]

        Returns:
            self
        """
        self.svm.fit(K_train, y_train)
        return self

    def predict(self, K_test: np.ndarray) -> np.ndarray:
        """
        Test kernel matrisi üzerinde tahmin yap.

        Args:
            K_test: Test kernel matrisi [N_test, N_train]

        Returns:
            y_pred: Tahminler [N_test]
        """
        return self.svm.predict(K_test)

    def predict_proba(self, K_test: np.ndarray) -> np.ndarray:
        """Sınıf olasılıklarını döndür [N_test, 2]."""
        return self.svm.predict_proba(K_test)


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 5: Ana Çalıştırma Fonksiyonu
# ─────────────────────────────────────────────────────────────────────────────

def run_quantum_kernel_ids(
    n_samples: int = 200,
    n_qubits: int = 4,
    test_size: float = 0.2,
    C: float = 1.0,
    random_state: int = 42
) -> dict:
    """
    Tam QKSVM IDS pipeline'ı çalıştırır.

    Args:
        n_samples: Toplam örnek sayısı (küçük başla, kernel O(N²))
        n_qubits: Hedef qubit sayısı (= PCA boyutu)
        test_size: Test seti oranı
        C: SVM regularization
        random_state: Tekrar üretilebilirlik

    Returns:
        results: Tüm metrikler ve sonuçlar
    """
    print("=" * 60)
    print("  QFL-IDS: Quantum Kernel SVM Pipeline")
    print("=" * 60)

    # 1. Veri üret (veya gerçek veri yükle)
    print("\n[1/5] Veri yükleniyor / simüle ediliyor...")
    X, y = simulate_ciciot2023(n_samples=n_samples, random_state=random_state)
    print(f"      Toplam örnek: {len(X)}, Öznitelik: {X.shape[1]}")
    print(f"      Sınıf dağılımı — Normal: {(y==0).sum()}, Saldırı: {(y==1).sum()}")
    print(f"      Imbalance ratio: {(y==1).sum()/len(y):.3f}")

    # 2. Ön işleme
    print("\n[2/5] Veri ön işleme (RobustScaler → PCA → Angle Norm)...")
    preprocessor = IoTDataPreprocessor(n_components=n_qubits)
    X_encoded = preprocessor.fit_transform(X)
    pca_info = preprocessor.get_pca_info()
    print(f"      PCA sonrası boyut: {X_encoded.shape}")
    print(f"      Açıklanan varyans: {pca_info['total_explained_variance']:.4f}")

    # 3. Train/Test ayrımı
    print("\n[3/5] Train/Test ayrımı yapılıyor...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=test_size,
        stratify=y, random_state=random_state
    )
    print(f"      Train: {len(X_train)}, Test: {len(X_test)}")

    # 4. Quantum Kernel Matrisi hesapla
    print("\n[4/5] Quantum Kernel matrisi hesaplanıyor...")
    print("      (Bu işlem veri sayısına göre dakikalar sürebilir)")
    K_train = compute_kernel_matrix(X_train, show_progress=True)
    K_test = compute_kernel_matrix(X_test, X_train, show_progress=True)
    print(f"      K_train shape: {K_train.shape}")
    print(f"      K_test shape:  {K_test.shape}")

    # 5. QSVM eğit ve değerlendir
    print("\n[5/5] QSVM eğitimi ve değerlendirmesi...")
    qsvm = QuantumKernelSVM(C=C, class_weight='balanced')
    qsvm.fit(K_train, y_train)
    y_pred = qsvm.predict(K_test)

    # Metrikler
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    minority_recall = recall_score(y_test, y_pred, pos_label=1)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print("\n" + "=" * 60)
    print("  SONUÇLAR")
    print("=" * 60)
    print(f"  Accuracy:         {acc:.4f}")
    print(f"  Macro-F1:         {macro_f1:.4f}")
    print(f"  Minority Recall:  {minority_recall:.4f}  ← Saldırı tespiti")
    print(f"  False Positive Rate: {fpr:.4f}")
    print(f"\n  Confusion Matrix:\n  {cm}")
    print("\n  Sınıf Raporu:")
    print(classification_report(y_test, y_pred,
                                target_names=['Normal', 'Saldırı']))

    results = {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'minority_recall': minority_recall,
        'false_positive_rate': fpr,
        'confusion_matrix': cm.tolist(),
        'pca_explained_variance': pca_info['total_explained_variance'],
        'K_train': K_train,
        'K_test': K_test,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'model': qsvm,
        'preprocessor': preprocessor
    }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 6: Devre Görselleştirme ve Debug Araçları
# ─────────────────────────────────────────────────────────────────────────────

def print_circuit_diagram(x: Optional[np.ndarray] = None) -> None:
    """
    Kuantum devre şemasını yazdırır.

    Args:
        x: Örnek giriş vektörü (None ise rastgele kullanılır)
    """
    if x is None:
        x = np.random.uniform(0, np.pi, N_QUBITS)

    print("\nQuantum Feature Map Devresi:")
    print("-" * 50)

    @qml.qnode(dev)
    def circuit_for_drawing(x1: np.ndarray, x2: np.ndarray):
        angle_encoding_layer(x2)
        iqp_entanglement_layer(x2)
        angle_encoding_layer(x2)
        iqp_entanglement_layer(x2)
        qml.adjoint(angle_encoding_layer)(x1)
        qml.adjoint(iqp_entanglement_layer)(x1)
        qml.adjoint(angle_encoding_layer)(x1)
        qml.adjoint(iqp_entanglement_layer)(x1)
        return qml.probs(wires=range(N_QUBITS))

    print(qml.draw(circuit_for_drawing)(x, x))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Devre şemasını önce göster
    print_circuit_diagram()

    # Ana pipeline çalıştır
    # NOT: n_samples küçük tutun (200-300) — kernel hesaplama O(N²)
    results = run_quantum_kernel_ids(
        n_samples=150,     # Hızlı test için küçük veri
        n_qubits=4,        # 4 qubit = 4 PCA bileşeni
        test_size=0.25,
        C=10.0,            # Sınıf dengesizliğinde yüksek C önerilir
        random_state=42
    )

    print("\n[OK] ADIM 3 tamamlandı!")
    print(f"  Kaydedilen sonuçlar: macro_f1={results['macro_f1']:.4f}, "
          f"minority_recall={results['minority_recall']:.4f}")
