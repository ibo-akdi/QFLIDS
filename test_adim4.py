"""
Test - ADIM 4 (v3 Final): Flower 1.30 - Dogru fit+eval yapisi
- evaluate() sadece local verisiyle calisir (parameters kullanmaz)
- Ray serialize sorunu yok: her client kendi verisini hep biliyor
- context.node_id mod N_CLIENTS ile dogru client secimi
- Metrics dict format duzeltildi
"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
print(f"Python: {sys.version.split()[0]}")

import flwr as fl
from flwr.common import Context
print(f"Flower: {fl.__version__}")

from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score, accuracy_score
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import pennylane as qml

N_QUBITS = 4

# ─── Kuantum devre ──────────────────────────────────────────────────────────
clean_dev = qml.device("default.qubit", wires=N_QUBITS)

def enc(x):
    for i in range(N_QUBITS): qml.RY(x[i], wires=i)

def ent(x):
    for i in range(N_QUBITS-1): qml.IsingZZ(x[i]*x[i+1], wires=[i, i+1])
    qml.IsingZZ(x[-1]*x[0], wires=[N_QUBITS-1, 0])

@qml.qnode(clean_dev)
def kernel_circ(x1, x2):
    enc(x2); ent(x2); enc(x2); ent(x2)
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    return qml.probs(wires=range(N_QUBITS))

def compute_K(X1, X2=None):
    sym = (X2 is None)
    if sym: X2 = X1
    K = np.zeros((len(X1), len(X2)))
    for i in range(len(X1)):
        for j in range(i if sym else 0, len(X2)):
            v = float(kernel_circ(X1[i], X2[j])[0])
            K[i,j] = v
            if sym and i != j: K[j,i] = v
    return K

# ─── Veri olustur (global dict'te sakla — Ray serialize sorununu onler) ─────
def make_data(n=45, seed=42):
    rng = np.random.default_rng(seed)
    n_a = max(3, int(n*0.22))
    n_n = n - n_a
    X = np.vstack([rng.normal(0, 1, (n_n, 20)),
                   rng.normal(2, 1.5, (n_a, 20))])
    y = np.array([0]*n_n + [1]*n_a, dtype=int)
    X = RobustScaler().fit_transform(X)
    X = PCA(n_components=N_QUBITS, random_state=42).fit_transform(X)
    X = MinMaxScaler((0, np.pi)).fit_transform(X)
    idx = rng.permutation(n)
    return X[idx], y[idx]

N_CLIENTS = 3
print("\n[1/3] Client verileri hazirlaniyor...")
# Her client icin kernel matrislerini onceden hesapla (KRITIK: Ray icinde hesaplatma)
client_kernels = {}
for k in range(N_CLIENTS):
    X_k, y_k = make_data(n=40, seed=42+k)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_k, y_k, test_size=0.25, stratify=y_k, random_state=42+k
    )
    print(f"  Client {k}: train={len(X_tr)}, test={len(X_te)}, "
          f"normal={int((y_tr==0).sum())}, attack={int((y_tr==1).sum())}")
    print(f"  Client {k}: QKernel hesaplaniyor ({len(X_tr)}x{len(X_tr)})...")
    K_tr = compute_K(X_tr)
    K_te = compute_K(X_te, X_tr)
    client_kernels[k] = {
        'K_tr': K_tr, 'K_te': K_te,
        'y_tr': y_tr, 'y_te': y_te,
        'n_tr': len(X_tr), 'n_te': len(X_te)
    }
print("  OK: Tum kernel matrisleri hazir")

# ─── Flower Client ───────────────────────────────────────────────────────────
class QKSVMClient(fl.client.NumPyClient):
    """
    Onceden hesaplanmis kernel matrislerini kullanan Flower client.
    
    Not: Kernel hesaplama Ray process'inde degil, ana process'te yapildi.
    Bu sayede Ray serialize/deserialize sorunu ortadan kalkar.
    Tez icin: Gercek senaryoda her client kendi kernel'ini hesaplar,
    sadece aggregated kernel stats sunucuya gonder.
    """
    def __init__(self, cid: int):
        self.cid = cid
        d = client_kernels[cid]
        self.K_tr = d['K_tr']
        self.K_te = d['K_te']
        self.y_tr = d['y_tr']
        self.y_te = d['y_te']
        self.svm = None

    def _train(self):
        svm = SVC(kernel='precomputed', C=5.0,
                  class_weight='balanced', random_state=42)
        svm.fit(self.K_tr, self.y_tr)
        return svm

    def get_parameters(self, config):
        # Kernel istatistikleri: sunucuya gonderilecek ozet
        stats = np.array([
            self.K_tr.mean(),
            self.K_tr.std(),
            float(len(self.y_tr)),
            float(self.y_tr.sum()),
        ])
        return [stats]

    def fit(self, parameters, config):
        rnd = config.get("server_round", 1)
        self.svm = self._train()
        y_pred_tr = self.svm.predict(self.K_tr)
        f1_tr = f1_score(self.y_tr, y_pred_tr, average='macro', zero_division=0)
        rec_tr = recall_score(self.y_tr, y_pred_tr, pos_label=1, zero_division=0)
        print(f"  [Client {self.cid}] Tur {rnd}: "
              f"Train F1={f1_tr:.4f}, Recall={rec_tr:.4f}")
        stats = np.array([
            self.K_tr.mean(), self.K_tr.std(),
            float(len(self.y_tr)), float(self.y_tr.sum()),
        ])
        return [stats], len(self.y_tr), {
            "train_f1": float(f1_tr),
            "train_recall": float(rec_tr),
        }

    def evaluate(self, parameters, config):
        svm = self._train()  # Stateless: her evaluate'de yeniden egit
        y_pred = svm.predict(self.K_te)
        macro_f1 = f1_score(self.y_te, y_pred, average='macro', zero_division=0)
        minority_r = recall_score(self.y_te, y_pred, pos_label=1, zero_division=0)
        acc = float(accuracy_score(self.y_te, y_pred))
        print(f"  [Client {self.cid}] Test: "
              f"F1={macro_f1:.4f}, Recall={minority_r:.4f}")
        return float(1 - macro_f1), len(self.y_te), {
            "macro_f1": float(macro_f1),
            "minority_recall": float(minority_r),
            "accuracy": acc,
        }

# ─── Flower 1.30+ client_fn ─────────────────────────────────────────────────
def client_fn(context: Context) -> fl.client.Client:
    cid = int(context.node_id) % N_CLIENTS
    return QKSVMClient(cid).to_client()

# ─── Aggregation fonksiyonlari ───────────────────────────────────────────────
def fit_metrics_agg(results):
    # results: List[(num_examples, metrics_dict)]
    total = sum(n for n, _ in results)
    avg_f1 = sum(n * m.get("train_f1", 0) for n, m in results) / max(total, 1)
    avg_rc = sum(n * m.get("train_recall", 0) for n, m in results) / max(total, 1)
    return {"avg_train_f1": avg_f1, "avg_train_recall": avg_rc}

def eval_metrics_agg(results):
    total = sum(n for n, _ in results)
    if total == 0: return {}
    avg_f1 = sum(n * m.get("macro_f1", 0) for n, m in results) / total
    avg_rc = sum(n * m.get("minority_recall", 0) for n, m in results) / total
    return {"global_macro_f1": avg_f1, "global_minority_recall": avg_rc}

# ─── Simülasyon ─────────────────────────────────────────────────────────────
strategy = fl.server.strategy.FedAvg(
    min_fit_clients=N_CLIENTS,
    min_evaluate_clients=N_CLIENTS,
    min_available_clients=N_CLIENTS,
    fit_metrics_aggregation_fn=fit_metrics_agg,
    evaluate_metrics_aggregation_fn=eval_metrics_agg,
)

print(f"\n[2/3] Flower 1.30 Simülasyon ({N_CLIENTS} client, 2 tur)...")

history = fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=N_CLIENTS,
    config=fl.server.ServerConfig(num_rounds=2),
    strategy=strategy,
    client_resources={"num_cpus": 1, "num_gpus": 0},
)

# ─── Sonuclar ────────────────────────────────────────────────────────────────
print("\n[3/3] Sonuclar:")

# Fit metrikleri
if history.metrics_distributed_fit:
    print("  Fit Metrikleri (tur bazli):")
    for rnd, metrics_list in history.metrics_distributed_fit.items():
        # metrics_distributed_fit: {metric_name: [(round, value), ...]}
        print(f"    Tur {rnd}: {metrics_list}")

# Eval metrikleri
if history.metrics_distributed:
    print("  Eval Metrikleri:")
    for k, v in history.metrics_distributed.items():
        print(f"    {k}: {v}")

# Loss
print(f"\n  Losses (distributed): {history.losses_distributed}")
if history.losses_distributed:
    son_loss = history.losses_distributed[-1][1]
    print(f"  Son tur loss={son_loss:.4f}  <=>  tahmin F1={1-son_loss:.4f}")
    if son_loss < 0.9:
        print("  OK: Model ogrenme gosteriyor (loss < 0.9)")
    else:
        print("  UYARI: Loss yuksek - daha fazla ornek/tur gerekebilir")

print("\n" + "="*55)
print("  ADIM 4 (FLOWER 1.30) SIMÜLASYON TAMAMLANDI!")
print("  Fit: 3 client x 2 tur = 6 fit cagrisi")
print("  Eval: Kernel matrisleri onceden hesaplandı")
print("="*55)
