"""
=============================================================================
ADIM 4: Flower (flwr) ile Federated Quantum Kernel Learning
=============================================================================
Proje: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM
Yazar: [Tez Sahibi]

Bağımlılıklar:
  pip install flwr pennylane scikit-learn numpy

Mimari:
  - FlowerClient: Her IoT düğümü — local veriyle QKernel hesaplar
  - FlowerServer: Kernel istatistiklerini birleştirir (FedAvg)
  - FederatedQKSVM: Global QSVM modelini koordine eder

Çalıştırma (tek makinede simülasyon):
  python adim4_federated_qksvm.py

Gerçek dağıtık çalıştırma için:
  Terminal 1 (Server): python adim4_federated_qksvm.py --mode server
  Terminal 2 (Client): python adim4_federated_qksvm.py --mode client --cid 0
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import time
import numpy as np
import pickle
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import flwr as fl
from flwr.common import Context
from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes,
    GetParametersIns, GetParametersRes, Parameters,
    NDArrays, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
)
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy

from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score, accuracy_score, confusion_matrix

# Adım 3'ten temel bileşenleri import et
from adim3_quantum_kernel import (
    simulate_ciciot2023,
    IoTDataPreprocessor,
    compute_kernel_matrix,
    N_QUBITS
)


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 1: Heterojen IoT Client Veri Simülatörü
# ─────────────────────────────────────────────────────────────────────────────

def create_heterogeneous_clients(
    n_clients: int = 4,
    n_samples_per_client: int = 100,
    alpha: float = 0.5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Dirichlet dağılımı ile heterojen (Non-IID) IoT istemci verileri üretir.

    Dirichlet parametresi α:
      - α → 0.1: Tam heterojen (her client farklı saldırı tipi görür)
      - α → 1.0: Kısmen heterojen (gerçekçi IoT ağ senaryosu)
      - α → ∞: IID (tüm clientlar aynı dağılım)

    Args:
        n_clients: İstemci sayısı (IoT düğüm sayısı)
        n_samples_per_client: Her istemci için örnek sayısı
        alpha: Dirichlet heterojenlik parametresi
        random_state: Tekrar üretilebilirlik

    Returns:
        client_datasets: List[(X_k, y_k)] — her client için (özellikler, etiketler)
    """
    rng = np.random.default_rng(random_state)
    client_datasets = []

    # IoT cihaz tipleri ve hakim saldırı oranları (Dirichlet dağılımı)
    device_profiles = [
        {'name': 'Raspberry Pi (ICS)', 'attack_bias': 0.20},   # %20 saldırı
        {'name': 'IP Kamera',          'attack_bias': 0.10},   # %10 saldırı
        {'name': 'Akıllı Priz',        'attack_bias': 0.25},   # %25 saldırı
        {'name': 'Sensör Gateway',     'attack_bias': 0.15},   # %15 saldırı
    ]

    print(f"\n[Heterojen Veri] {n_clients} client, α={alpha}")
    print(f"{'Client':<12} {'Cihaz Tipi':<25} {'Normal':<10} {'Saldırı':<10} {'Ratio'}")
    print("-" * 65)

    for k in range(n_clients):
        profile = device_profiles[k % len(device_profiles)]

        # Dirichlet ile kısmen stokastik imbalance
        p_attack = rng.dirichlet([alpha, 1 - alpha])[0]
        p_attack = np.clip(p_attack, 0.05, 0.45)  # gerçekçi sınırlar

        n_attack = max(1, int(n_samples_per_client * p_attack))
        n_normal = n_samples_per_client - n_attack

        X_k, y_k = simulate_ciciot2023(
            n_samples=n_samples_per_client,
            imbalance_ratio=p_attack,
            random_state=random_state + k
        )

        client_datasets.append((X_k, y_k))
        print(f"  Client {k:<6} {profile['name']:<25} "
              f"{(y_k==0).sum():<10} {(y_k==1).sum():<10} "
              f"{(y_k==1).sum()/len(y_k):.2f}")

    return client_datasets


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 2: Flower Client — Local Quantum Kernel Hesaplama
# ─────────────────────────────────────────────────────────────────────────────

class FederatedQKSVMClient(fl.client.NumPyClient):
    """
    Federated Quantum Kernel SVM Client.

    Her IoT düğümü bu client'ı çalıştırır. Local veri hiçbir zaman
    sunucuya gönderilmez — yalnızca kernel istatistikleri iletilir.

    Mahremiyet: Raw data → Client | Kernel stats → Server

    Lifecycle:
        1. get_parameters() → Mevcut model parametrelerini paylaş
        2. fit()            → Local quantum kernel hesapla + QSVM eğit
        3. evaluate()       → Local test seti üzerinde değerlendir
    """

    def __init__(
        self,
        client_id: int,
        X_local: np.ndarray,
        y_local: np.ndarray,
        n_components: int = N_QUBITS,
        C: float = 1.0,
        kernel_subsample: int = 80
    ) -> None:
        """
        Args:
            client_id: İstemci kimliği (loglama için)
            X_local: Local eğitim verisi (ham, ön işlenmemiş)
            y_local: Local etiketler
            n_components: PCA bileşen sayısı (= qubit sayısı)
            C: SVM regularization
            kernel_subsample: Kernel hesaplama için kullanılacak maksimum örnek
                              (O(N²) karmaşıklığı yönetmek için)
        """
        self.client_id = client_id
        self.X_local = X_local
        self.y_local = y_local
        self.n_components = n_components
        self.C = C
        self.kernel_subsample = kernel_subsample

        # Ön işleme pipeline (her client bağımsız)
        self.preprocessor = IoTDataPreprocessor(n_components=n_components)

        # Local QSVM modeli
        self.local_svm: Optional[SVC] = None

        # Kernel matrisi (ADIM 5'te sunucuya gönderilecek istatistikler)
        self.K_local: Optional[np.ndarray] = None
        self.X_encoded: Optional[np.ndarray] = None

        # Train/test ayrımı
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_local, y_local, test_size=0.2,
            stratify=y_local if y_local.sum() > 1 else None,
            random_state=42 + client_id
        )

        print(f"  [Client {client_id}] Başlatıldı: "
              f"Train={len(self.X_train)}, Test={len(self.X_test)}, "
              f"Attack_ratio={y_local.mean():.2f}")

    def get_parameters(self, config: Dict) -> NDArrays:
        """
        Mevcut model parametrelerini döndürür.

        Federated learning'de sunucu bu metodu çağırarak başlangıç
        parametrelerini alır (ilk tur için sıfır kernel döner).

        Returns:
            parameters: Kernel matrisinin düzleştirilmiş versiyonu
        """
        if self.K_local is None:
            # İlk tur — boş (sıfır) parametreler gönder
            dummy = np.zeros((1, 1))
            return [dummy]
        # Kernel matrisinin istatistiklerini gönder (kompakt temsil)
        kernel_stats = self._compute_kernel_statistics(self.K_local)
        return [kernel_stats]

    def fit(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar]
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Local Quantum Kernel hesapla ve QSVM eğit.

        Bu metod:
          1. Ham veriyi kuantum encoding için hazırlar
          2. Local quantum kernel matrisini hesaplar
          3. Cost-sensitive QSVM'yi eğitir
          4. Kernel istatistiklerini sunucuya gönderir (raw veri değil!)

        Args:
            parameters: Sunucudan gelen global model parametreleri
            config: Federated training konfigürasyonu

        Returns:
            updated_params: Güncellenmiş local parametreler (kernel stats)
            n_samples: Local eğitim örnek sayısı (aggregation ağırlığı için)
            metrics: Local eğitim metrikleri
        """
        start_time = time.time()
        round_num = config.get("server_round", 1)
        print(f"\n  [Client {self.client_id}] Tur {round_num} — Eğitim başlıyor...")

        # 1. Ön işleme (ilk tur)
        if self.X_encoded is None:
            self.X_encoded_train = self.preprocessor.fit_transform(self.X_train)
            self.X_encoded_test = self.preprocessor.transform(self.X_test)

        # 2. Kernel hesaplama için örnekleme (büyük veri setleri için)
        idx = self._get_subsample_indices(self.X_encoded_train)
        X_sub = self.X_encoded_train[idx]
        y_sub = self.y_train[idx]

        # 3. Local Quantum Kernel Matrisi hesapla
        print(f"    Quantum kernel hesaplanıyor ({len(X_sub)}×{len(X_sub)} matris)...")
        self.K_local = compute_kernel_matrix(X_sub, show_progress=False)

        # 4. Cost-Sensitive QSVM eğitimi
        # class_weight='balanced': C_+ = C * (N_- / N_+)
        self.local_svm = SVC(
            kernel='precomputed',
            C=self.C,
            class_weight='balanced',  # Sınıf dengesizliği çözümü
            probability=True,
            random_state=42
        )
        self.local_svm.fit(self.K_local, y_sub)

        # 5. Local test değerlendirmesi
        K_test_local = compute_kernel_matrix(
            self.X_encoded_test, X_sub, show_progress=False
        )
        y_pred_local = self.local_svm.predict(K_test_local)

        local_f1 = f1_score(self.y_test, y_pred_local, average='macro',
                            zero_division=0)
        local_recall = recall_score(self.y_test, y_pred_local, pos_label=1,
                                    zero_division=0)
        training_time = time.time() - start_time

        print(f"    [Client {self.client_id}] Local F1={local_f1:.4f}, "
              f"Recall={local_recall:.4f}, Süre={training_time:.1f}s")

        # 6. Kernel istatistiklerini hazırla (sunucuya gönderilecek)
        kernel_stats = self._compute_kernel_statistics(self.K_local)

        metrics = {
            "local_macro_f1": float(local_f1),
            "local_minority_recall": float(local_recall),
            "training_time_sec": float(training_time),
            "n_attack_samples": int(y_sub.sum()),
            "kernel_mean": float(self.K_local.mean()),
        }

        return [kernel_stats], len(X_sub), metrics

    def evaluate(
        self,
        parameters: NDArrays,
        config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        Local test seti üzerinde değerlendirme yapar.

        Args:
            parameters: Sunucudan gelen global parametreler
            config: Değerlendirme konfigürasyonu

        Returns:
            loss: Pseudo-loss (1 - macro_f1)
            n_samples: Test örnek sayısı
            metrics: Detaylı metrikler
        """
        if self.local_svm is None:
            return 1.0, len(self.y_test), {"error": "Model henüz eğitilmedi"}

        # Test kernel matrisini hesapla
        idx = self._get_subsample_indices(self.X_encoded_train)
        X_sub = self.X_encoded_train[idx]

        K_eval = compute_kernel_matrix(
            self.X_encoded_test, X_sub, show_progress=False
        )
        y_pred = self.local_svm.predict(K_eval)

        macro_f1 = f1_score(self.y_test, y_pred, average='macro', zero_division=0)
        minority_recall = recall_score(
            self.y_test, y_pred, pos_label=1, zero_division=0
        )
        acc = accuracy_score(self.y_test, y_pred)

        cm = confusion_matrix(self.y_test, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        loss = 1.0 - macro_f1  # proxy loss

        print(f"  [Client {self.client_id}] Eval: "
              f"Acc={acc:.4f}, F1={macro_f1:.4f}, "
              f"Recall={minority_recall:.4f}, FPR={fpr:.4f}")

        return loss, len(self.y_test), {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "minority_recall": float(minority_recall),
            "false_positive_rate": float(fpr),
        }

    def _get_subsample_indices(self, X: np.ndarray) -> np.ndarray:
        """
        Kernel hesaplama için stratified örnekleme indeksleri döndürür.

        Args:
            X: Özellik matrisi

        Returns:
            indices: Seçilen örnek indeksleri
        """
        n = len(X)
        if n <= self.kernel_subsample:
            return np.arange(n)
        rng = np.random.default_rng(42 + self.client_id)
        return rng.choice(n, size=self.kernel_subsample, replace=False)

    def _compute_kernel_statistics(self, K: np.ndarray) -> np.ndarray:
        """
        Kernel matrisinin kompakt istatistiksel özetini hesaplar.

        Mahremiyet: Tam kernel matrisi yerine istatistikler gönderilir.
        Bu, sunucunun orijinal veriye erişimini engeller.

        Args:
            K: Kernel matrisi [N, N]

        Returns:
            stats: İstatistiksel özet vektörü
        """
        # Kernel matrisinin özet istatistikleri
        # (Gerçek implementasyonda differential privacy gürültüsü eklenebilir)
        diag = np.diag(K)  # Öz-kernel değerleri (normalizasyon için)
        off_diag = K[~np.eye(K.shape[0], dtype=bool)]  # Çapraz-kernel değerleri

        stats = np.array([
            K.mean(),               # Ortalama kernel benzerliği
            K.std(),                # Kernel varyasyonu
            off_diag.mean(),        # Sınıflar arası ortalama benzerlik
            off_diag.std(),         # Sınıflar arası varyasyon
            diag.mean(),            # Öz-benzerlik
            float(K.shape[0]),      # Matris boyutu (aggregation ağırlığı)
        ])
        return stats


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 3: Flower Server Stratejisi — Kernel Aggregation
# ─────────────────────────────────────────────────────────────────────────────

class QuantumKernelFedAvg(FedAvg):
    """
    Kuantum Kernel için özelleştirilmiş FedAvg Stratejisi.

    Standart FedAvg'ın üzerine:
      1. Ağırlıklı kernel istatistikleri aggregation
      2. Client heterogeneity analizi
      3. Round-bazlı metrik loglama eklendi.
    """

    def __init__(
        self,
        n_clients: int = 4,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        **kwargs
    ) -> None:
        super().__init__(
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            **kwargs
        )
        self.n_clients = n_clients
        self.round_metrics: List[Dict] = []
        print(f"\n[Server] Kuantum Kernel FedAvg başlatıldı: "
              f"{n_clients} istemci bekleniyor")

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException]
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Client kernel istatistiklerini ağırlıklı ortalama ile birleştirir.

        Ağırlık: wₖ = |Dₖ| / Σⱼ |Dⱼ|  (veri büyüklüğüne orantılı)

        Args:
            server_round: Mevcut federated learning turu
            results: Client sonuçları [(proxy, FitRes)]
            failures: Başarısız istemciler

        Returns:
            aggregated_params: Birleştirilmiş global parametreler
            metrics_aggregated: Aggregation metrikleri
        """
        if not results:
            return None, {}

        print(f"\n[Server] Tur {server_round} — {len(results)} client'tan "
              f"sonuç birleştiriliyor...")

        # Ağırlıklı ortalama hesapla
        total_samples = sum(fit_res.num_examples for _, fit_res in results)
        weights = [fit_res.num_examples / total_samples for _, fit_res in results]

        # Kernel istatistikleri aggregation (ağırlıklı)
        all_stats = []
        for (proxy, fit_res), weight in zip(results, weights):
            params_arrays = parameters_to_ndarrays(fit_res.parameters)
            if len(params_arrays) > 0 and params_arrays[0].shape != (1, 1):
                weighted_stats = params_arrays[0] * weight
                all_stats.append(weighted_stats)

        if all_stats:
            aggregated_stats = np.sum(all_stats, axis=0)
        else:
            aggregated_stats = np.zeros(6)

        # Client heterogeneity analizi
        client_f1s = [
            fit_res.metrics.get("local_macro_f1", 0.0)
            for _, fit_res in results
        ]
        client_recalls = [
            fit_res.metrics.get("local_minority_recall", 0.0)
            for _, fit_res in results
        ]

        heterogeneity_gap = max(client_f1s) - min(client_f1s) if client_f1s else 0.0
        avg_f1 = np.mean(client_f1s) if client_f1s else 0.0
        avg_recall = np.mean(client_recalls) if client_recalls else 0.0
        comm_cost_kb = total_samples * 6 * 8 / 1024  # bytes → KB

        print(f"  Global Avg Macro-F1:    {avg_f1:.4f}")
        print(f"  Global Avg Recall:      {avg_recall:.4f}")
        print(f"  Client Heterojenliği:   {heterogeneity_gap:.4f}")
        print(f"  İletişim Maliyeti:      {comm_cost_kb:.2f} KB (kernel stats)")

        round_metric = {
            'round': server_round,
            'avg_f1': avg_f1,
            'avg_recall': avg_recall,
            'heterogeneity_gap': heterogeneity_gap,
            'comm_cost_kb': comm_cost_kb,
            'n_active_clients': len(results),
            'total_samples': total_samples,
        }
        self.round_metrics.append(round_metric)

        metrics_agg = {
            "avg_macro_f1": float(avg_f1),
            "avg_minority_recall": float(avg_recall),
            "client_heterogeneity_gap": float(heterogeneity_gap),
            "communication_cost_kb": float(comm_cost_kb),
        }

        return ndarrays_to_parameters([aggregated_stats]), metrics_agg

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[BaseException]
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """
        Client değerlendirme sonuçlarını birleştirir.
        """
        if not results:
            return None, {}

        total_samples = sum(ev.num_examples for _, ev in results)
        weighted_loss = sum(
            ev.loss * ev.num_examples / total_samples for _, ev in results
        )

        all_metrics = [ev.metrics for _, ev in results]
        agg_metrics = {
            "global_accuracy": np.mean([m.get("accuracy", 0) for m in all_metrics]),
            "global_macro_f1": np.mean([m.get("macro_f1", 0) for m in all_metrics]),
            "global_minority_recall": np.mean(
                [m.get("minority_recall", 0) for m in all_metrics]
            ),
            "global_fpr": np.mean(
                [m.get("false_positive_rate", 1) for m in all_metrics]
            ),
        }

        print(f"\n  [Server Eval] Tur {server_round}:")
        for k, v in agg_metrics.items():
            print(f"    {k}: {float(v):.4f}")

        return float(weighted_loss), {k: float(v) for k, v in agg_metrics.items()}

    def get_round_summary(self) -> Dict:
        """Tüm turların özet raporunu döndürür."""
        if not self.round_metrics:
            return {}
        return {
            'n_rounds': len(self.round_metrics),
            'final_avg_f1': self.round_metrics[-1]['avg_f1'],
            'final_avg_recall': self.round_metrics[-1]['avg_recall'],
            'total_comm_cost_kb': sum(m['comm_cost_kb'] for m in self.round_metrics),
            'avg_heterogeneity_gap': np.mean(
                [m['heterogeneity_gap'] for m in self.round_metrics]
            ),
            'rounds': self.round_metrics
        }


# ─────────────────────────────────────────────────────────────────────────────
# BÖLÜM 4: Simülasyon Modu — Flower Simulation API
# ─────────────────────────────────────────────────────────────────────────────

def run_federated_simulation(
    n_clients: int = 4,
    n_rounds: int = 3,
    n_samples_per_client: int = 80,
    alpha: float = 0.5,
    C: float = 5.0,
    kernel_subsample: int = 60,
    random_state: int = 42
) -> Dict:
    """
    Tek makinede Flower Simulation API ile federated öğrenme simüle eder.

    Bu fonksiyon, gerçek dağıtık altyapı olmadan federated learning
    davranışını test etmenizi sağlar.

    Args:
        n_clients: Toplam IoT istemci sayısı
        n_rounds: Federatif öğrenme tur sayısı
        n_samples_per_client: Her istemci için örnek sayısı
        alpha: Dirichlet heterojenlik parametresi (küçük = daha heterojen)
        C: SVM regularization
        kernel_subsample: Kernel hesaplama alt-örneklem boyutu
        random_state: Tekrar üretilebilirlik

    Returns:
        summary: Federated öğrenme özeti ve metrikleri
    """
    print("=" * 60)
    print("  Federated Quantum Kernel SVM — Simülasyon Modu")
    print("=" * 60)

    # 1. Heterojen client veri setleri oluştur
    print("\n[1/3] Heterojen IoT istemci verileri oluşturuluyor...")
    client_datasets = create_heterogeneous_clients(
        n_clients=n_clients,
        n_samples_per_client=n_samples_per_client,
        alpha=alpha,
        random_state=random_state
    )

    # 2. Client factory fonksiyonu (Flower 1.30+ API)
    def client_fn(context: Context) -> fl.client.Client:
        """
        Flower 1.30+ zorunlu imza: context: Context alir, Client doner.
        context.node_id ile client kimligini al.
        """
        client_id = int(context.node_id) % n_clients
        X_local, y_local = client_datasets[client_id]
        return FederatedQKSVMClient(
            client_id=client_id,
            X_local=X_local,
            y_local=y_local,
            n_components=N_QUBITS,
            C=C,
            kernel_subsample=kernel_subsample
        ).to_client()  # Flower 1.30+ zorunlu!

    # 3. Server stratejisini tanimla
    def fit_metrics_agg(metrics):
        total = sum(n for n, _ in metrics)
        avg_f1 = sum(n * m.get('local_macro_f1', 0) for n, m in metrics) / max(total, 1)
        return {'avg_local_f1': avg_f1}

    def eval_metrics_agg(metrics):
        total = sum(n for n, _ in metrics)
        avg_f1 = sum(n * m.get('macro_f1', 0) for n, m in metrics) / max(total, 1)
        avg_rc = sum(n * m.get('minority_recall', 0) for n, m in metrics) / max(total, 1)
        return {'global_macro_f1': avg_f1, 'global_minority_recall': avg_rc}

    strategy = QuantumKernelFedAvg(
        n_clients=n_clients,
        min_fit_clients=max(2, n_clients // 2),
        min_evaluate_clients=max(2, n_clients // 2),
        min_available_clients=n_clients,
        fit_metrics_aggregation_fn=fit_metrics_agg,
        evaluate_metrics_aggregation_fn=eval_metrics_agg,
    )

    # 4. Federated simülasyonu başlat
    print(f"\n[2/3] Federated simülasyon başlıyor...")
    print(f"      {n_clients} client, {n_rounds} tur, α={alpha}")

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=n_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
    )

    # 5. Sonuçları topla
    print("\n[3/3] Sonuçlar derleniyor...")
    summary = strategy.get_round_summary()
    summary['history'] = {
        'losses_distributed': history.losses_distributed,
        'metrics_distributed': history.metrics_distributed,
        'metrics_distributed_fit': history.metrics_distributed_fit,
    }

    _print_federated_summary(summary)
    return summary


def _print_federated_summary(summary: Dict) -> None:
    """Federated öğrenme özet tablosunu yazdırır."""
    print("\n" + "=" * 60)
    print("  FEDERATED ÖĞRENME ÖZETİ")
    print("=" * 60)
    print(f"  Toplam Tur:         {summary.get('n_rounds', 'N/A')}")
    print(f"  Son Global F1:      {summary.get('final_avg_f1', 0):.4f}")
    print(f"  Son Global Recall:  {summary.get('final_avg_recall', 0):.4f}")
    print(f"  Toplam İletişim:    {summary.get('total_comm_cost_kb', 0):.2f} KB")
    print(f"  Ort. Heterojenlik:  {summary.get('avg_heterogeneity_gap', 0):.4f}")

    if 'rounds' in summary:
        print("\n  Tur Bazlı İlerleme:")
        print(f"  {'Tur':<6} {'F1':<10} {'Recall':<10} {'Comm(KB)':<12} {'Hetero Gap'}")
        print("  " + "-" * 50)
        for r in summary['rounds']:
            print(f"  {r['round']:<6} {r['avg_f1']:<10.4f} "
                  f"{r['avg_recall']:<10.4f} "
                  f"{r['comm_cost_kb']:<12.2f} "
                  f"{r['heterogeneity_gap']:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Federated Quantum Kernel SVM — IoT IDS"
    )
    parser.add_argument(
        "--mode", choices=["simulate", "server", "client"],
        default="simulate",
        help="Çalıştırma modu"
    )
    parser.add_argument("--n_clients", type=int, default=4)
    parser.add_argument("--n_rounds", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Dirichlet heterojenlik parametresi")
    parser.add_argument("--cid", type=str, default="0",
                        help="Client ID (gerçek dağıtık modda kullanılır)")
    args = parser.parse_args()

    if args.mode == "simulate":
        # Tek makinede simülasyon (önerilen başlangıç noktası)
        summary = run_federated_simulation(
            n_clients=args.n_clients,
            n_rounds=args.n_rounds,
            n_samples_per_client=80,
            alpha=args.alpha,
            C=5.0,
            kernel_subsample=50,
            random_state=42
        )
        print(f"\n[OK] ADIM 4 tamamlandı! Federated QFL-IDS simülasyonu bitti.")

    elif args.mode == "server":
        # Gerçek dağıtık sunucu modu
        strategy = QuantumKernelFedAvg(
            n_clients=args.n_clients,
            min_fit_clients=args.n_clients,
            min_available_clients=args.n_clients,
        )
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=args.n_rounds),
            strategy=strategy,
        )
    else:
        print(f"Client modu gerçek dağıtık implementasyon için: "
              f"python adim4_federated_qksvm.py --mode client --cid {args.cid}")
