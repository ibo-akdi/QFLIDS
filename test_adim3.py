"""
Smoke Test - ADIM 3: Quantum Kernel (self-contained, Windows cp1254 safe)
PennyLane 0.42.x ile test edilmistir.
"""
import sys
import numpy as np

print(f"Python: {sys.version.split()[0]}")

import pennylane as qml
print(f"PennyLane: {qml.__version__}")

from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score

# ─── 1. Veri simülasyonu ────────────────────────────────────────────────────

def simulate_data(n=100, d=105, ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    n_atk = max(2, int(n * ratio))
    n_nrm = n - n_atk
    X = np.vstack([rng.normal(0, 1, (n_nrm, d)),
                   rng.normal(2, 1.5, (n_atk, d))])
    y = np.concatenate([np.zeros(n_nrm, int), np.ones(n_atk, int)])
    idx = rng.permutation(n)
    return X[idx], y[idx]

print("\n[1/5] Veri simulasyonu...")
X, y = simulate_data(n=100)
print(f"  OK: X={X.shape}, y={y.shape}, attack={y.mean():.2f}")

# ─── 2. On isleme ────────────────────────────────────────────────────────────

print("\n[2/5] RobustScaler + PCA (105->4) + [0,pi] olcekleme...")
N_QUBITS = 4
scaler   = RobustScaler().fit(X)
X_sc     = scaler.transform(X)
pca      = PCA(n_components=N_QUBITS, random_state=42).fit(X_sc)
X_pca    = pca.transform(X_sc)
ev       = pca.explained_variance_ratio_.sum()
mms      = MinMaxScaler((0, np.pi)).fit(X_pca)
X_enc    = mms.transform(X_pca)
print(f"  OK: X_enc={X_enc.shape}, EV={ev:.3f}, "
      f"range=[{X_enc.min():.2f}, {X_enc.max():.2f}]")

# ─── 3. Quantum devre (dogru adjoint sirasi) ─────────────────────────────────

print("\n[3/5] Quantum Kernel Devresi (4-qubit)...")

dev = qml.device("default.qubit", wires=N_QUBITS)

def encoding_layer(x):
    """Angle Encoding: RY(xi) her qubit icin."""
    for i in range(N_QUBITS):
        qml.RY(x[i], wires=i)

def entangle_layer(x):
    """IQP: ZZ rotasyonlari komsu qubitler arasinda."""
    for i in range(N_QUBITS - 1):
        qml.IsingZZ(x[i] * x[i+1], wires=[i, i+1])
    qml.IsingZZ(x[N_QUBITS-1] * x[0], wires=[N_QUBITS-1, 0])

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    """
    K(x1,x2) = |<0| U†(x1) U(x2) |0>|²

    U(x) = enc(x) * ent(x) * enc(x) * ent(x)  [2 katman]
    U†(x) = ent†(x) * enc†(x) * ent†(x) * enc†(x)  [ters sira!]
    """
    # U(x2)
    encoding_layer(x2);  entangle_layer(x2)
    encoding_layer(x2);  entangle_layer(x2)
    # U†(x1) — TERS SIRADA
    qml.adjoint(entangle_layer)(x1)
    qml.adjoint(encoding_layer)(x1)
    qml.adjoint(entangle_layer)(x1)
    qml.adjoint(encoding_layer)(x1)
    return qml.probs(wires=range(N_QUBITS))

# Self-kernel testi: K(x,x) yaklasik 1 olmali
x0 = X_enc[0]
p_self = float(kernel_circuit(x0, x0)[0])
print(f"  K(x0,x0) = {p_self:.6f}  (beklenti: ~1.0)")

# Farkli vektorler: K(xi,xj) in [0,1]
p_diff = float(kernel_circuit(X_enc[0], X_enc[5])[0])
print(f"  K(x0,x5) = {p_diff:.6f}  (beklenti: 0-1 arasi)")

assert p_self > 0.95, f"K(x,x) cok dusuk: {p_self:.4f} — adjoint hatasi var!"
assert 0 <= p_diff <= 1.0 + 1e-6, f"K arasinda disi: {p_diff}"
print("  OK: Kernel degerleri dogru aralikta")

# ─── 4. 10x10 kernel matrisi ─────────────────────────────────────────────────

print("\n[4/5] 10x10 Kernel Matrisi...")
N = 10
K = np.zeros((N, N))
for i in range(N):
    for j in range(i, N):
        v = float(kernel_circuit(X_enc[i], X_enc[j])[0])
        K[i, j] = v;  K[j, i] = v

diag = np.diag(K)
print(f"  Shape: {K.shape}")
print(f"  Kosegen: min={diag.min():.4f}, max={diag.max():.4f}, "
      f"mean={diag.mean():.4f}")
print(f"  Simetrik: {np.allclose(K, K.T, atol=1e-6)}")

assert np.allclose(K, K.T, atol=1e-6), "Kernel matrisi simetrik degil!"
assert np.all(K >= -1e-6) and np.all(K <= 1+1e-6), "Kernel [0,1] disinda!"
assert diag.mean() > 0.80, f"Kosegen ortalaması cok dusuk: {diag.mean():.4f}"
print("  OK: Kernel matrisi gecerli")

# ─── 5. Cost-sensitive QSVM ──────────────────────────────────────────────────

print("\n[5/5] Cost-Sensitive QSVM (30 ornek)...")
N_SVM = 30
X_s = X_enc[:N_SVM]
y_s = y[:N_SVM]

# 30 ornekle kernel matrisi
K_s = np.zeros((N_SVM, N_SVM))
for i in range(N_SVM):
    for j in range(i, N_SVM):
        v = float(kernel_circuit(X_s[i], X_s[j])[0])
        K_s[i, j] = v;  K_s[j, i] = v

uniq = np.unique(y_s)
print(f"  Siniflar: {uniq}, Normal={int((y_s==0).sum())}, Saldiri={int((y_s==1).sum())}")

if len(uniq) > 1:
    svm = SVC(kernel='precomputed', C=5.0,
              class_weight='balanced', probability=True, random_state=42)
    svm.fit(K_s, y_s)
    y_pred = svm.predict(K_s)
    f1  = f1_score(y_s, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_s, y_pred, pos_label=1, zero_division=0)
    print(f"  Train F1={f1:.4f}, Minority-Recall={rec:.4f}")
    print("  OK: QSVM calisti")
else:
    print("  SKIP: Sadece 1 sinif var (n_svm cok kucuk) — beklenen durum")

print("\n" + "="*55)
print("  TUM TESTLER BASARILI - ADIM 3 calisıyor!")
print("="*55)
