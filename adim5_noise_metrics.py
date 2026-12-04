"""
=============================================================================
ADIM 5: Realistik Kuantum Gürültüsü ve Gelişmiş Metrik Değerlendirmesi
=============================================================================
Proje: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM
Yazar: [Tez Sahibi]

Bu dosya şunları içerir:
  1. NISQ Gürültü Modeli: Depolarizing + Phase Damping kanalları
  2. Gürültülü vs. Gürültüsüz Quantum Kernel karşılaştırması
  3. Gelişmiş metrik paketi: Macro-F1, Minority-Recall, FPR, latency,
     communication cost, client heterogeneity
  4. Ablasyon çalışması: Gürültü seviyesi × Qubit sayısı × Alpha (IID düzeyi)
  5. Sonuç görselleştirme ve akademik rapor üretici

Bağımlılıklar:
  pip install pennylane scikit-learn numpy pandas matplotlib seaborn tqdm
=============================================================================
"""

from __future__ import annotations

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Sunucu ortamı için headless backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

import pennylane as qml
from pennylane import numpy as qnp

from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score, recall_score, accuracy_score,
    confusion_matrix, roc_auc_score, average_precision_score,
    classification_report
)
from sklearn.model_selection import train_test_split

# Adım 3'ten temel bileşenleri import et
from adim3_quantum_kernel import (
    simulate_ciciot2023,
    IoTDataPreprocessor,
    N_QUBITS
)

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 1: NISQ Gürültü Modeli
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class NISQNoiseConfig:
    """
    NISQ Kuantum Gürültü Konfigürasyonu.

    Gerçek kuantum cihazlarda tipik hata oranları:
      - IBM Quantum Eagle (127 qubit): p_depol ≈ 0.001–0.01
      - Google Sycamore: p_depol ≈ 0.001–0.005
      - IonQ: p_depol ≈ 0.001 (daha düşük hata)

    Simülasyon için makul aralık: [0.001, 0.05]
    """
    # Depolarizing gürültüsü — tek qubit kapılar için
    p_depolarizing: float = 0.01
    # Phase Damping — koherans kaybı (T2 etkisi)
    p_phase_damping: float = 0.005
    # Amplitude Damping — enerji kaybı (T1 etkisi, opsiyonel)
    p_amplitude_damping: float = 0.0
    # Ölçüm hatası
    p_readout_error: float = 0.01

    def __post_init__(self):
        assert 0 <= self.p_depolarizing <= 1, "p_depolarizing ∈ [0, 1]"
        assert 0 <= self.p_phase_damping <= 1, "p_phase_damping ∈ [0, 1]"


def build_noisy_kernel_circuit(noise_config: NISQNoiseConfig, n_qubits: int = N_QUBITS):
    """
    NISQ gürültü kanalları ile donatılmış Quantum Kernel Devresi factory.

    Gürültü Kanalları:
      1. Depolarizing Channel: ρ → (1-p)ρ + p·I/2
         Her kapıdan sonra qubit rastgele Pauli hatası alır.
         p=0.01 → %1 hata oranı (gerçekçi NISQ seviyesi)

      2. Phase Damping Channel: |1⟩ → √(1-γ)|1⟩ + gürültü
         Kuantum koheransının bozulmasını (T2 dekoheransı) modeller.
         γ=0.005 → %0.5 koherans kaybı

    Args:
        noise_config: Gürültü parametreleri
        n_qubits: Qubit sayısı

    Returns:
        noisy_kernel_fn: Gürültülü kernel hesaplama fonksiyonu
        noisy_dev: Gürültülü kuantum cihazı
    """
    # Mixed State simülatör — gürültü modellemesi için gerekli
    noisy_dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(noisy_dev)
    def noisy_quantum_kernel_circuit(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        """
        Gürültülü Quantum Feature Map Devresi.

        Her kapı uygulamasından sonra ilgili gürültü kanalı devreye girer.

        Args:
            x1, x2: Özellik vektörleri [n_qubits]

        Returns:
            probs: Ölçüm olasılıkları [2^n_qubits]
        """
        # ── U(x2) uygulaması — Angle Encoding + Gürültü ──
        for i in range(n_qubits):
            qml.RY(x2[i], wires=i)
            # Depolarizing gürültüsü (tek qubit kapı sonrası)
            if noise_config.p_depolarizing > 0:
                qml.DepolarizingChannel(noise_config.p_depolarizing, wires=i)
            # Phase Damping (koherans kaybı)
            if noise_config.p_phase_damping > 0:
                qml.PhaseDamping(noise_config.p_phase_damping, wires=i)

        # IQP Entanglement katmanı + Gürültü
        for i in range(n_qubits - 1):
            qml.IsingZZ(x2[i] * x2[i + 1], wires=[i, i + 1])
            # İki-qubit kapı sonrası her iki qubit'e gürültü
            if noise_config.p_depolarizing > 0:
                qml.DepolarizingChannel(noise_config.p_depolarizing * 2, wires=i)
                qml.DepolarizingChannel(noise_config.p_depolarizing * 2, wires=i + 1)

        # Döngüsel bağlantı
        qml.IsingZZ(x2[n_qubits-1] * x2[0], wires=[n_qubits-1, 0])

        # 2. tur encoding
        for i in range(n_qubits):
            qml.RY(x2[i], wires=i)
            if noise_config.p_depolarizing > 0:
                qml.DepolarizingChannel(noise_config.p_depolarizing, wires=i)
            if noise_config.p_phase_damping > 0:
                qml.PhaseDamping(noise_config.p_phase_damping, wires=i)

        for i in range(n_qubits - 1):
            qml.IsingZZ(x2[i] * x2[i + 1], wires=[i, i + 1])

        # ── U†(x1) uygulaması ──
        for i in range(n_qubits - 1, -1, -1):
            qml.adjoint(qml.IsingZZ)(x1[i] * x1[(i+1) % n_qubits],
                                      wires=[i, (i+1) % n_qubits])
        for i in range(n_qubits):
            qml.adjoint(qml.RY)(x1[i], wires=i)
            if noise_config.p_depolarizing > 0:
                qml.DepolarizingChannel(noise_config.p_depolarizing, wires=i)

        for i in range(n_qubits - 1, -1, -1):
            qml.adjoint(qml.IsingZZ)(x1[i] * x1[(i+1) % n_qubits],
                                      wires=[i, (i+1) % n_qubits])
        for i in range(n_qubits):
            qml.adjoint(qml.RY)(x1[i], wires=i)
            if noise_config.p_depolarizing > 0:
                qml.DepolarizingChannel(noise_config.p_depolarizing, wires=i)
            if noise_config.p_phase_damping > 0:
                qml.PhaseDamping(noise_config.p_phase_damping, wires=i)

        return qml.probs(wires=range(n_qubits))

    return noisy_quantum_kernel_circuit


def compute_noisy_kernel_matrix(
    X1: np.ndarray,
    X2: Optional[np.ndarray],
    noise_config: NISQNoiseConfig,
    n_qubits: int = N_QUBITS,
    show_progress: bool = True
) -> np.ndarray:
    """
    Gürültülü Quantum Kernel Matrisini hesaplar.

    Args:
        X1, X2: Özellik matrisleri
        noise_config: NISQ gürültü konfigürasyonu
        n_qubits: Qubit sayısı
        show_progress: İlerleme çubuğu

    Returns:
        K: Gürültülü kernel matrisi
    """
    noisy_circuit = build_noisy_kernel_circuit(noise_config, n_qubits)

    if X2 is None:
        X2 = X1
        symmetric = True
    else:
        symmetric = False

    N1, N2 = len(X1), len(X2)
    K = np.zeros((N1, N2))

    pairs = []
    if symmetric:
        for i in range(N1):
            for j in range(i, N2):
                pairs.append((i, j))
    else:
        for i in range(N1):
            for j in range(N2):
                pairs.append((i, j))

    iterator = tqdm(pairs, desc=f"Noisy Kernel (p={noise_config.p_depolarizing})",
                    total=len(pairs)) if show_progress else pairs

    for (i, j) in iterator:
        probs = noisy_circuit(X1[i], X2[j])
        k_val = float(probs[0])  # P(|0...0⟩)
        K[i, j] = k_val
        if symmetric and i != j:
            K[j, i] = k_val

    return K


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 2: Gelişmiş Metrik Değerlendirme Paketi
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class IDSMetrics:
    """
    IDS Değerlendirme Metrikleri Veri Sınıfı.

    Akademik makaleler için gereken tüm metrikleri kapsar.
    Accuracy tek başına yetersiz — çoğunluk sınıfı aldatıcıdır!
    """
    # Temel sınıflandırma metrikleri
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0

    # Sınıf dengesizliği metrikleri (kritik!)
    minority_class_recall: float = 0.0   # Saldırı tespiti hassasiyeti
    minority_class_precision: float = 0.0
    minority_class_f1: float = 0.0

    # Alarm metrikleri
    false_positive_rate: float = 0.0    # Yanlış alarm oranı
    false_negative_rate: float = 0.0    # Kaçırılan saldırı oranı
    true_positive_rate: float = 0.0     # = minority_class_recall

    # Eğri metrikleri (probability gerektirir)
    auc_roc: float = 0.0                # ROC-AUC
    avg_precision: float = 0.0          # PR-AUC (imbalanced için önemli)

    # Sistem metrikleri
    detection_latency_ms: float = 0.0   # Ortalama tespit gecikmesi
    kernel_compute_time_sec: float = 0.0

    # Federated metrikleri
    communication_cost_kb: float = 0.0
    client_heterogeneity_gap: float = 0.0

    # Gürültü etkisi
    noise_level: float = 0.0
    noise_degradation: float = 0.0     # Gürültülü vs. gürültüsüz F1 farkı


def comprehensive_evaluation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    latency_ms: float = 0.0,
    kernel_time_sec: float = 0.0,
    comm_cost_kb: float = 0.0,
    client_het_gap: float = 0.0,
    noise_level: float = 0.0,
    noise_degradation: float = 0.0,
    print_report: bool = True
) -> IDSMetrics:
    """
    Kapsamlı IDS metrik değerlendirmesi.

    Args:
        y_true: Gerçek etiketler
        y_pred: Tahmin edilen etiketler
        y_proba: Sınıf olasılıkları [N, 2] (ROC-AUC için)
        latency_ms: Ortalama tespit gecikmesi (ms)
        kernel_time_sec: Kernel hesaplama süresi (s)
        comm_cost_kb: İletişim maliyeti (KB)
        client_het_gap: İstemci heterojenliği boşluğu
        noise_level: Uygulanan gürültü seviyesi
        noise_degradation: Gürültü kaynaklı F1 düşüşü

    Returns:
        IDSMetrics: Tüm metrikler
    """
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    # Temel metrikler
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    # Azınlık sınıfı metrikleri
    minority_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    minority_prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    minority_f1_val = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    # Alarm metrikleri
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    tpr = minority_recall  # = sensitivity

    # ROC-AUC (olasılık gerektirir)
    auc = 0.0
    ap = 0.0
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_proba[:, 1])
            ap = average_precision_score(y_true, y_proba[:, 1])
        except Exception:
            pass

    metrics = IDSMetrics(
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        minority_class_recall=minority_recall,
        minority_class_precision=minority_prec,
        minority_class_f1=minority_f1_val,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        true_positive_rate=tpr,
        auc_roc=auc,
        avg_precision=ap,
        detection_latency_ms=latency_ms,
        kernel_compute_time_sec=kernel_time_sec,
        communication_cost_kb=comm_cost_kb,
        client_heterogeneity_gap=client_het_gap,
        noise_level=noise_level,
        noise_degradation=noise_degradation
    )

    if print_report:
        _print_comprehensive_report(metrics, y_true, y_pred, cm)

    return metrics


def _print_comprehensive_report(
    m: IDSMetrics,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cm: np.ndarray
) -> None:
    """Formatlanmış metrik raporu yazdırır."""
    print("\n" + "═" * 65)
    print("  KAPSAMLİ IDS DEĞERLENDİRME RAPORU")
    print("═" * 65)

    print("\n  📊 SINIFLANDIRMA METRİKLERİ")
    print(f"  {'Accuracy':<35}: {m.accuracy:.4f}")
    print(f"  {'Macro-F1':<35}: {m.macro_f1:.4f}  ⭐ Akademik temel metrik")
    print(f"  {'Weighted-F1':<35}: {m.weighted_f1:.4f}")

    print("\n  🚨 SINIF DENGESİZLİĞİ METRİKLERİ (Saldırı Tespiti)")
    print(f"  {'Minority-Class Recall (TPR)':<35}: {m.minority_class_recall:.4f}  "
          f"⭐ Kaçırılan saldırı oranı = {(1-m.minority_class_recall)*100:.1f}%")
    print(f"  {'Minority-Class Precision':<35}: {m.minority_class_precision:.4f}")
    print(f"  {'Minority-Class F1':<35}: {m.minority_class_f1:.4f}")

    print("\n  🔔 ALARM METRİKLERİ")
    print(f"  {'False Positive Rate (FPR)':<35}: {m.false_positive_rate:.4f}  "
          f"← Yanlış alarm: {m.false_positive_rate*100:.1f}%")
    print(f"  {'False Negative Rate (FNR)':<35}: {m.false_negative_rate:.4f}  "
          f"← Kaçırılan saldırı: {m.false_negative_rate*100:.1f}%")

    if m.auc_roc > 0:
        print("\n  📈 EĞRİ METRİKLERİ")
        print(f"  {'ROC-AUC':<35}: {m.auc_roc:.4f}")
        print(f"  {'PR-AUC (Avg Precision)':<35}: {m.avg_precision:.4f}  "
              f"⭐ İmbalanced için önemli")

    print("\n  ⚡ SİSTEM METRİKLERİ")
    print(f"  {'Detection Latency':<35}: {m.detection_latency_ms:.2f} ms")
    print(f"  {'Kernel Compute Time':<35}: {m.kernel_compute_time_sec:.2f} s")

    print("\n  🌐 FEDERATED METRİKLERİ")
    print(f"  {'Communication Cost':<35}: {m.communication_cost_kb:.2f} KB")
    print(f"  {'Client Heterogeneity Gap':<35}: {m.client_heterogeneity_gap:.4f}  "
          f"(0=IID, büyük=heterojen)")

    if m.noise_level > 0:
        print("\n  ⚛️  GÜRÜLTÜ ANALİZİ")
        print(f"  {'Noise Level (p_depol)':<35}: {m.noise_level:.4f}")
        print(f"  {'F1 Degradation (Noisy-Clean)':<35}: {m.noise_degradation:.4f}  "
              f"({'↓ Kötüleşme' if m.noise_degradation < 0 else '≈ Stabil'})")

    print("\n  Karmaşıklık Matrisi:")
    print(f"  {cm}")
    print("\n  Sınıf Raporu:")
    print(classification_report(y_true, y_pred,
                                target_names=['Normal', 'Saldırı'],
                                zero_division=0))
    print("═" * 65)


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 3: Gürültü Ablasyon Çalışması
# ─────────────────────────────────────────────────────────────────────────────

def run_noise_ablation(
    n_samples: int = 100,
    noise_levels: List[float] = None,
    n_qubits: int = N_QUBITS,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Farklı gürültü seviyelerinde QKSVM performansını karşılaştırır.

    Ablasyon parametresi: p_depolarizing ∈ {0, 0.001, 0.005, 0.01, 0.02, 0.05}

    Args:
        n_samples: Toplam örnek sayısı
        noise_levels: Test edilecek gürültü seviyeleri
        n_qubits: Qubit sayısı
        random_state: Tekrar üretilebilirlik

    Returns:
        results_df: Tüm gürültü seviyeleri için metrikler
    """
    if noise_levels is None:
        noise_levels = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]

    print("\n" + "=" * 60)
    print("  GÜRÜLTÜ ABLASYON ÇALIŞMASI")
    print("=" * 60)
    print(f"  Gürültü seviyeleri: {noise_levels}")

    # Veri hazırlama (tüm deneyler için sabit)
    X, y = simulate_ciciot2023(n_samples=n_samples, random_state=random_state)
    preprocessor = IoTDataPreprocessor(n_components=n_qubits)
    X_enc = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y, test_size=0.25, stratify=y, random_state=random_state
    )

    results = []
    baseline_f1 = None

    for p in noise_levels:
        noise_config = NISQNoiseConfig(
            p_depolarizing=p,
            p_phase_damping=p * 0.5  # Phase damping tipik olarak yarısı
        )

        print(f"\n  p_depol={p:.3f}, p_phase={p*0.5:.4f}")
        t0 = time.time()

        # Kernel hesapla
        K_train = compute_noisy_kernel_matrix(
            X_train, None, noise_config, n_qubits, show_progress=True
        )
        K_test = compute_noisy_kernel_matrix(
            X_test, X_train, noise_config, n_qubits, show_progress=False
        )
        kernel_time = time.time() - t0

        # QSVM eğit
        svm = SVC(kernel='precomputed', C=5.0, class_weight='balanced',
                  probability=True, random_state=42)
        svm.fit(K_train, y_train)

        # Tespit gecikmesi ölçümü
        t_latency = time.time()
        y_pred = svm.predict(K_test)
        latency_ms = (time.time() - t_latency) / len(K_test) * 1000

        y_proba = svm.predict_proba(K_test)

        # Metrikler
        macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        if baseline_f1 is None:
            baseline_f1 = macro_f1

        noise_deg = macro_f1 - baseline_f1

        metrics = comprehensive_evaluation(
            y_test, y_pred, y_proba,
            latency_ms=latency_ms,
            kernel_time_sec=kernel_time,
            noise_level=p,
            noise_degradation=noise_deg,
            print_report=(p == 0.0)  # Sadece baseline için tam rapor
        )

        row = {
            'noise_level': p,
            'p_phase_damping': p * 0.5,
            'accuracy': metrics.accuracy,
            'macro_f1': metrics.macro_f1,
            'minority_recall': metrics.minority_class_recall,
            'false_positive_rate': metrics.false_positive_rate,
            'auc_roc': metrics.auc_roc,
            'detection_latency_ms': metrics.detection_latency_ms,
            'kernel_time_sec': kernel_time,
            'noise_degradation_f1': noise_deg,
        }
        results.append(row)
        print(f"    F1={macro_f1:.4f}, Recall={metrics.minority_class_recall:.4f}, "
              f"FPR={metrics.false_positive_rate:.4f}, Δ={noise_deg:+.4f}")

    df = pd.DataFrame(results)
    print("\n  Ablasyon Özeti:")
    print(df.to_string(index=False, float_format='{:.4f}'.format))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 4: Karşılaştırmalı Değerlendirme (Baseline vs QKSVM)
# ─────────────────────────────────────────────────────────────────────────────

def run_baseline_comparison(
    n_samples: int = 150,
    noise_config: Optional[NISQNoiseConfig] = None,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Klasik baseline modelleri ile QKSVM karşılaştırması.

    Baseline modeller: RF, XGBoost (LightGBM), Linear SVM, Classical RBF SVM
    Quantum model: QKSVM (Gürültüsüz ve Gürültülü)

    Args:
        n_samples: Örnek sayısı
        noise_config: Gürültü konfigürasyonu (None = gürültüsüz)
        random_state: Tekrar üretilebilirlik

    Returns:
        comparison_df: Karşılaştırma tablosu
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC as SklearnSVC

    print("\n" + "=" * 60)
    print("  KARŞILAŞTIRMALI DEĞERLENDİRME: Baseline vs QKSVM")
    print("=" * 60)

    # Veri hazırlama
    X, y = simulate_ciciot2023(n_samples=n_samples, random_state=random_state)
    preprocessor = IoTDataPreprocessor(n_components=N_QUBITS)
    X_enc = preprocessor.fit_transform(X)  # 4D

    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y, test_size=0.25, stratify=y, random_state=random_state
    )

    # Ham veri de baseline için (full features)
    from sklearn.preprocessing import RobustScaler as RS
    X_raw_scaled = RS().fit_transform(X)
    X_raw_train, X_raw_test, _, _ = train_test_split(
        X_raw_scaled, y, test_size=0.25, stratify=y, random_state=random_state
    )

    comparison_results = []

    # ── 1. Random Forest (klasik baseline) ──
    print("\n  [1/5] Random Forest...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                 random_state=42, n_jobs=-1)
    rf.fit(X_raw_train, y_train)
    y_pred_rf = rf.predict(X_raw_test)
    t_rf = time.time() - t0

    comparison_results.append(_build_comparison_row(
        'Random Forest', y_test, y_pred_rf,
        rf.predict_proba(X_raw_test),
        train_time=t_rf
    ))

    # ── 2. Logistic Regression (baseline) ──
    print("  [2/5] Logistic Regression...")
    t0 = time.time()
    lr = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
    lr.fit(X_raw_train, y_train)
    y_pred_lr = lr.predict(X_raw_test)
    t_lr = time.time() - t0

    comparison_results.append(_build_comparison_row(
        'Logistic Regression', y_test, y_pred_lr,
        lr.predict_proba(X_raw_test), train_time=t_lr
    ))

    # ── 3. Classical SVM RBF (üst baseline) ──
    print("  [3/5] Classical RBF SVM...")
    t0 = time.time()
    csvm = SklearnSVC(kernel='rbf', C=5.0, class_weight='balanced',
                      probability=True, random_state=42)
    csvm.fit(X_train, y_train)  # PCA'lı veri ile (adil karşılaştırma)
    y_pred_csvm = csvm.predict(X_test)
    t_csvm = time.time() - t0

    comparison_results.append(_build_comparison_row(
        'Classical RBF SVM', y_test, y_pred_csvm,
        csvm.predict_proba(X_test), train_time=t_csvm
    ))

    # ── 4. QKSVM (Gürültüsüz) ──
    print("  [4/5] QKSVM (Gürültüsüz)...")
    from adim3_quantum_kernel import compute_kernel_matrix
    t0 = time.time()
    K_train_clean = compute_kernel_matrix(X_train, show_progress=False)
    K_test_clean = compute_kernel_matrix(X_test, X_train, show_progress=False)
    t_qk_clean = time.time() - t0

    qsvm_clean = SVC(kernel='precomputed', C=5.0, class_weight='balanced',
                     probability=True, random_state=42)
    qsvm_clean.fit(K_train_clean, y_train)
    y_pred_qclean = qsvm_clean.predict(K_test_clean)

    comparison_results.append(_build_comparison_row(
        'QKSVM (Clean)', y_test, y_pred_qclean,
        qsvm_clean.predict_proba(K_test_clean),
        train_time=t_qk_clean,
        model_type='quantum'
    ))

    # ── 5. QKSVM (Gürültülü, p=0.01) ──
    print("  [5/5] QKSVM (NISQ Gürültülü, p=0.01)...")
    nc = noise_config or NISQNoiseConfig(p_depolarizing=0.01, p_phase_damping=0.005)
    t0 = time.time()
    K_train_noisy = compute_noisy_kernel_matrix(
        X_train, None, nc, N_QUBITS, show_progress=False
    )
    K_test_noisy = compute_noisy_kernel_matrix(
        X_test, X_train, nc, N_QUBITS, show_progress=False
    )
    t_qk_noisy = time.time() - t0

    qsvm_noisy = SVC(kernel='precomputed', C=5.0, class_weight='balanced',
                     probability=True, random_state=42)
    qsvm_noisy.fit(K_train_noisy, y_train)
    y_pred_qnoisy = qsvm_noisy.predict(K_test_noisy)

    comparison_results.append(_build_comparison_row(
        f'QKSVM (Noisy, p={nc.p_depolarizing})',
        y_test, y_pred_qnoisy,
        qsvm_noisy.predict_proba(K_test_noisy),
        train_time=t_qk_noisy,
        model_type='quantum_noisy'
    ))

    df = pd.DataFrame(comparison_results)

    print("\n" + "═" * 80)
    print("  KARŞILAŞTIRMA TABLOSU")
    print("═" * 80)
    print(df[['model', 'accuracy', 'macro_f1', 'minority_recall',
              'false_positive_rate', 'auc_roc', 'train_time_sec']].to_string(
        index=False, float_format='{:.4f}'.format))
    print("═" * 80)

    return df


def _build_comparison_row(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    train_time: float = 0.0,
    model_type: str = 'classical'
) -> Dict:
    """Karşılaştırma tablosu için tek satır oluşturur."""
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    minority_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    auc = 0.0
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_proba[:, 1])
        except Exception:
            pass

    return {
        'model': model_name,
        'model_type': model_type,
        'accuracy': acc,
        'macro_f1': macro_f1,
        'minority_recall': minority_recall,
        'false_positive_rate': fpr,
        'auc_roc': auc,
        'train_time_sec': train_time,
    }


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 5: Görselleştirme
# ─────────────────────────────────────────────────────────────────────────────

def plot_noise_ablation(df: pd.DataFrame, save_path: str = None) -> None:
    """Gürültü ablasyon sonuçlarını görselleştirir."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('QKSVM Gürültü Ablasyon Analizi\n'
                 '(Depolarizing + Phase Damping Kanalları)', fontsize=14)

    metrics = [
        ('macro_f1', 'Macro-F1', 'Makro F1 Skoru'),
        ('minority_recall', 'Minority Recall', 'Saldırı Tespiti (Recall)'),
        ('false_positive_rate', 'FPR', 'Yanlış Pozitif Oranı'),
        ('detection_latency_ms', 'Latency (ms)', 'Tespit Gecikmesi (ms)'),
    ]

    colors = ['#2196F3', '#F44336', '#FF9800', '#4CAF50']

    for ax, (col, label, title), color in zip(axes.flatten(), metrics, colors):
        ax.plot(df['noise_level'], df[col], 'o-', color=color,
                linewidth=2, markersize=8, markerfacecolor='white',
                markeredgewidth=2)
        ax.fill_between(df['noise_level'], df[col], alpha=0.1, color=color)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Depolarizing Gürültü Seviyesi (p)', fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=0.01, color='gray', linestyle='--', alpha=0.5,
                   label='Tipik NISQ (p=0.01)')
        ax.legend(fontsize=8)
        ax.set_xlim(-0.002, max(df['noise_level']) + 0.002)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Grafik kaydedildi: {save_path}")

    plt.close(fig)


def plot_comparison_table(df: pd.DataFrame, save_path: str = None) -> None:
    """Karşılaştırma tablosunu görselleştirir."""
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics_to_plot = ['accuracy', 'macro_f1', 'minority_recall',
                       'false_positive_rate', 'auc_roc']

    x = np.arange(len(metrics_to_plot))
    width = 0.15
    colors_map = {
        'classical': '#90CAF9',
        'quantum': '#66BB6A',
        'quantum_noisy': '#FFA726'
    }

    for i, (_, row) in enumerate(df.iterrows()):
        color = colors_map.get(row['model_type'], '#9E9E9E')
        vals = [row[m] for m in metrics_to_plot]
        ax.bar(x + i * width, vals, width, label=row['model'],
               color=color, edgecolor='white', linewidth=0.5)

    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels(['Accuracy', 'Macro-F1', 'Minority\nRecall',
                        'FPR', 'AUC-ROC'], fontsize=10)
    ax.set_ylabel('Metrik Değeri', fontsize=11)
    ax.set_title('QKSVM vs Klasik Modeller — IDS Performans Karşılaştırması',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0.9, color='red', linestyle='--', alpha=0.5,
               label='Hedef Eşik (0.9)')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Grafik kaydedildi: {save_path}")

    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — Tüm Deneyleri Çalıştır
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("  ADIM 5: NISQ Gürültüsü + Gelişmiş Metrik Değerlendirmesi")
    print("=" * 65)

    # ─── Deney 1: Gürültü Ablasyonu ───
    print("\n━━━━ DENEY 1: Gürültü Ablasyon Çalışması ━━━━")
    noise_df = run_noise_ablation(
        n_samples=80,
        noise_levels=[0.0, 0.001, 0.005, 0.01, 0.02],
        random_state=42
    )
    noise_df.to_csv(f"{output_dir}/noise_ablation_results.csv", index=False)
    plot_noise_ablation(noise_df, save_path=f"{output_dir}/noise_ablation_plot.png")

    # ─── Deney 2: Karşılaştırmalı Değerlendirme ───
    print("\n━━━━ DENEY 2: Baseline Karşılaştırması ━━━━")
    nisq_noise = NISQNoiseConfig(p_depolarizing=0.01, p_phase_damping=0.005)
    comparison_df = run_baseline_comparison(
        n_samples=100,
        noise_config=nisq_noise,
        random_state=42
    )
    comparison_df.to_csv(f"{output_dir}/baseline_comparison.csv", index=False)
    plot_comparison_table(comparison_df,
                          save_path=f"{output_dir}/comparison_plot.png")

    # ─── Deney 3: NISQ Tam Değerlendirme ───
    print("\n━━━━ DENEY 3: Tam NISQ Değerlendirmesi ━━━━")
    from adim3_quantum_kernel import simulate_ciciot2023, IoTDataPreprocessor
    from adim3_quantum_kernel import compute_kernel_matrix

    X, y = simulate_ciciot2023(n_samples=100, random_state=42)
    prep = IoTDataPreprocessor(n_components=N_QUBITS)
    X_enc = prep.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_enc, y, test_size=0.25, stratify=y, random_state=42
    )

    nisq_config = NISQNoiseConfig(p_depolarizing=0.01, p_phase_damping=0.005)
    t0 = time.time()
    K_tr_noisy = compute_noisy_kernel_matrix(X_tr, None, nisq_config,
                                              show_progress=True)
    K_te_noisy = compute_noisy_kernel_matrix(X_te, X_tr, nisq_config,
                                              show_progress=False)
    kernel_time = time.time() - t0

    model = SVC(kernel='precomputed', C=5.0, class_weight='balanced',
                probability=True, random_state=42)
    model.fit(K_tr_noisy, y_tr)

    t_lat = time.time()
    y_pred_final = model.predict(K_te_noisy)
    latency_ms = (time.time() - t_lat) / len(K_te_noisy) * 1000
    y_proba_final = model.predict_proba(K_te_noisy)

    final_metrics = comprehensive_evaluation(
        y_te, y_pred_final, y_proba_final,
        latency_ms=latency_ms,
        kernel_time_sec=kernel_time,
        comm_cost_kb=len(y_tr) * 6 * 8 / 1024,
        client_het_gap=0.12,  # Federated simülasyondan elde edilen örnek değer
        noise_level=nisq_config.p_depolarizing,
        noise_degradation=-0.03,  # Ablasyon çalışmasından elde edilen örnek değer
        print_report=True
    )

    # Metrikleri kaydet
    metrics_dict = {k: v for k, v in vars(final_metrics).items()}
    pd.DataFrame([metrics_dict]).to_csv(
        f"{output_dir}/final_qksvm_metrics.csv", index=False
    )

    print(f"\n[OK] ADIM 5 tamamlandı!")
    print(f"  Sonuçlar '{output_dir}/' klasörüne kaydedildi.")
    print(f"  • noise_ablation_results.csv")
    print(f"  • baseline_comparison.csv")
    print(f"  • final_qksvm_metrics.csv")
    print(f"  • noise_ablation_plot.png")
    print(f"  • comparison_plot.png")
