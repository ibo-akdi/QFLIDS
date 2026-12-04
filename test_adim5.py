"""
Test - ADIM 5: NISQ Gurultu Modeli (self-contained)
DepolarizingChannel + PhaseDamping - PennyLane 0.42.x
"""
import sys, numpy as np
print(f"Python: {sys.version.split()[0]}")
import pennylane as qml
print(f"PennyLane: {qml.__version__}")

N_QUBITS = 4

# --- Veri + on isleme ---
def make_data(n=60, seed=42):
    rng = np.random.default_rng(seed)
    from sklearn.preprocessing import RobustScaler, MinMaxScaler
    from sklearn.decomposition import PCA
    X = np.vstack([rng.normal(0,1,(int(n*0.85),105)),
                   rng.normal(2,1.5,(int(n*0.15),105))])
    y = np.array([0]*int(n*0.85) + [1]*int(n*0.15))
    X = RobustScaler().fit_transform(X)
    X = PCA(n_components=N_QUBITS, random_state=42).fit_transform(X)
    X = MinMaxScaler((0, np.pi)).fit_transform(X)
    return X, y

X, y = make_data()
print(f"Veri: {X.shape}, attack={y.mean():.2f}")

# --- Gurultulu devre ---
print("\n[1/3] Gurultulu kuantum cihazi (default.mixed)...")
noisy_dev = qml.device("default.mixed", wires=N_QUBITS)

def enc(x):
    for i in range(N_QUBITS): qml.RY(x[i], wires=i)

def ent(x):
    for i in range(N_QUBITS-1): qml.IsingZZ(x[i]*x[i+1], wires=[i, i+1])
    qml.IsingZZ(x[-1]*x[0], wires=[N_QUBITS-1, 0])

@qml.qnode(noisy_dev)
def noisy_kernel(x1, x2, p_dep=0.01, p_phase=0.005):
    # U(x2) + gurultu
    enc(x2)
    for i in range(N_QUBITS):
        qml.DepolarizingChannel(p_dep, wires=i)
        qml.PhaseDamping(p_phase, wires=i)
    ent(x2)
    enc(x2)
    for i in range(N_QUBITS):
        qml.DepolarizingChannel(p_dep, wires=i)
    ent(x2)
    # U†(x1) + gurultu
    qml.adjoint(ent)(x1)
    qml.adjoint(enc)(x1)
    for i in range(N_QUBITS):
        qml.DepolarizingChannel(p_dep, wires=i)
    qml.adjoint(ent)(x1)
    qml.adjoint(enc)(x1)
    for i in range(N_QUBITS):
        qml.DepolarizingChannel(p_dep, wires=i)
        qml.PhaseDamping(p_phase, wires=i)
    return qml.probs(wires=range(N_QUBITS))

# Self-kernel: gurultulu olsa da makul olmali
k_self = float(noisy_kernel(X[0], X[0], p_dep=0.01, p_phase=0.005)[0])
print(f"  Gurultulu K(x,x) = {k_self:.6f}  (beklenti: 0.5-1.0, gurultu ile duser)")
assert k_self > 0.3, f"Cok dusuk: {k_self}"
print("  OK: Gurultulu devre calisiyor")

# --- Gurultu seviyeleri karsilastirma ---
print("\n[2/3] Gurultu ablasyon (5 ornek, 3 seviye)...")
N_test = 5
p_levels = [0.0, 0.01, 0.05]
results = {}

for p in p_levels:
    K = np.zeros((N_test, N_test))
    for i in range(N_test):
        for j in range(i, N_test):
            if p == 0.0:
                # Gurultusuz: default.qubit kullan
                clean_dev = qml.device("default.qubit", wires=N_QUBITS)
                @qml.qnode(clean_dev)
                def clean_kernel(x1, x2):
                    enc(x2); ent(x2); enc(x2); ent(x2)
                    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
                    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
                    return qml.probs(wires=range(N_QUBITS))
                v = float(clean_kernel(X[i], X[j])[0])
            else:
                v = float(noisy_kernel(X[i], X[j], p_dep=p, p_phase=p*0.5)[0])
            K[i,j] = v; K[j,i] = v
    diag_mean = np.diag(K).mean()
    results[p] = diag_mean
    print(f"  p={p:.3f}: kosegen_ort={diag_mean:.4f}")

assert results[0.0] > results[0.05], "Gurultu artinca deger dusmeliydi!"
print("  OK: Gurultu artinca fidelity dusüyor (beklenen davranis)")

# --- Metrik testi ---
print("\n[3/3] IDSMetrics hesaplama testi...")
from sklearn.metrics import f1_score, recall_score, accuracy_score, confusion_matrix

# Sahte tahminler ile metrik test et
y_true = np.array([0,0,0,0,0,1,1,1,0,0])
y_pred = np.array([0,0,0,1,0,1,1,0,0,0])

acc    = accuracy_score(y_true, y_pred)
mf1    = f1_score(y_true, y_pred, average='macro', zero_division=0)
recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
cm     = confusion_matrix(y_true, y_pred)
tn,fp,fn,tp = cm.ravel()
fpr = fp/(fp+tn)

print(f"  Accuracy:        {acc:.4f}")
print(f"  Macro-F1:        {mf1:.4f}")
print(f"  Minority-Recall: {recall:.4f}")
print(f"  FPR:             {fpr:.4f}")
print(f"  Confusion:\n{cm}")
assert 0 <= acc <= 1
assert 0 <= mf1 <= 1
print("  OK: Tum metrikler gecerli aralikta")

print("\n" + "="*50)
print("  ADIM 5 TESTLERI BASARILI!")
print("="*50)
