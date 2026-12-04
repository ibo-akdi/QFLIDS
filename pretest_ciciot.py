"""
Hizli on test: Veri yukle, PCA yap, 5x5 kernel cikar — buyuk calistirma oncesi
"""
import sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = r"C:\Users\acer\OneDrive\Masaüstü\tez\CICIOT23"
N_QUBITS = 4

print("=== ON TEST: Veri + Kernel Dogrulama ===\n")

# Kucuk ornek yukle
print("[1/4] 50 ornek yukleniyor (train.csv, ilk chunk)...")
t0 = time.time()
chunks = []
n_b, n_a = 0, 0
for chunk in pd.read_csv(f"{DATA_DIR}/train/train.csv", chunksize=10000):
    benign = chunk[chunk['label']=='BenignTraffic']
    attack = chunk[chunk['label']!='BenignTraffic']
    if n_b < 15 and len(benign)>0:
        take = benign.sample(min(15-n_b, len(benign)), random_state=42)
        chunks.append(take); n_b += len(take)
    if n_a < 35 and len(attack)>0:
        take = attack.sample(min(35-n_a, len(attack)), random_state=42)
        chunks.append(take); n_a += len(take)
    if n_b >= 15 and n_a >= 35: break

df = pd.concat(chunks).sample(frac=1, random_state=42).reset_index(drop=True)
X = df.drop(columns=['label']).select_dtypes(include=[np.number]).values
y = (df['label']!='BenignTraffic').astype(int).values
X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)
print(f"  OK: X={X.shape}, Benign={int((y==0).sum())}, Attack={int((y==1).sum())}, {time.time()-t0:.1f}s")
print(f"  Ozellikler: {X.shape[1]} adet")

# On isleme
print("\n[2/4] RobustScaler + PCA + [0,pi] olcekleme...")
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
X = RobustScaler().fit_transform(X)
pca = PCA(n_components=N_QUBITS, random_state=42)
X = pca.fit_transform(X)
ev = pca.explained_variance_ratio_.sum()
X = MinMaxScaler((0, np.pi)).fit_transform(X)
print(f"  OK: X={X.shape}, EV={ev:.3f}, range=[{X.min():.2f},{X.max():.2f}]")

# Quantum kernel
print("\n[3/4] 5x5 Quantum Kernel (dogrulama)...")
import pennylane as qml
dev = qml.device("default.qubit", wires=N_QUBITS)

def enc(x):
    for i in range(N_QUBITS): qml.RY(x[i], wires=i)
def ent(x):
    for i in range(N_QUBITS-1): qml.IsingZZ(x[i]*x[i+1], wires=[i,i+1])
    qml.IsingZZ(x[-1]*x[0], wires=[N_QUBITS-1, 0])

@qml.qnode(dev)
def kcirc(x1, x2):
    enc(x2); ent(x2); enc(x2); ent(x2)
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    return qml.probs(wires=range(N_QUBITS))

t0 = time.time()
K5 = np.zeros((5,5))
for i in range(5):
    for j in range(i, 5):
        v = float(kcirc(X[i], X[j])[0])
        K5[i,j]=v; K5[j,i]=v
print(f"  5x5 kernel: {time.time()-t0:.1f}s")
print(f"  Kosegen: {np.diag(K5)}")
print(f"  Simetrik: {np.allclose(K5, K5.T)}")
assert np.allclose(K5, K5.T, atol=1e-5)
assert np.diag(K5).min() > 0.95

# SVM
print("\n[4/4] Mini QSVM (50 ornek)...")
from sklearn.svm import SVC
from sklearn.metrics import f1_score
K_full = np.zeros((50,50))
for i in range(50):
    for j in range(i, 50):
        v = float(kcirc(X[i], X[j])[0])
        K_full[i,j]=v; K_full[j,i]=v
print(f"  Kernel hesaplandi: {time.time()-t0:.1f}s")
svm = SVC(kernel='precomputed', C=5.0, class_weight='balanced', random_state=42)
svm.fit(K_full, y)
y_pred = svm.predict(K_full)
f1 = f1_score(y, y_pred, average='macro', zero_division=0)
print(f"  Train F1={f1:.4f} (50 ornek, gercek CICIoT2023)")

print("\n" + "="*50)
print("  ON TEST BASARILI - Buyuk calistirma hazir!")
print("  run_ciciot2023.py calistirilabilir")
print("="*50)
print(f"\nBuyuk calistirma icin tahmini kernel suresi:")
print(f"  {300}x{300} kernel: ~{300**2 * 0.012 / 60:.0f} dakika")
print(f"  {100}x{300} test kernel: ~{100*300 * 0.012 / 60:.0f} dakika")
