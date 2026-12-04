"""
=============================================================================
QFL-IDS: CICIoT2023 Gercek Veri ile Tam Pipeline Calismasi
=============================================================================
Bu script terminal ciktisini hem ekrana hem terminal.txt dosyasina kaydeder.

Calistirma:
    $env:PYTHONIOENCODING="utf-8"
    python run_ciciot2023.py 2>&1 | Tee-Object -FilePath terminal.txt
=============================================================================
"""
import sys, time, warnings, os
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ─── Cikti hem ekran hem dosya ──────────────────────────────────────────────
LOG_FILE = os.path.join(os.path.dirname(__file__), "terminal.txt")

class Tee:
    """stdout'u hem terminale hem dosyaya yonlendir."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Tee(LOG_FILE)

SEP = "=" * 65

def log(msg=""):
    print(msg)

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

t_start = time.time()

log(SEP)
log("  QFL-IDS: CICIoT2023 Gercek Veri Pipeline")
log(f"  Tarih: {time.strftime('%Y-%m-%d %H:%M:%S')}")
log(SEP)

# ─── Konfigurasyonlar ────────────────────────────────────────────────────────
DATA_DIR    = r"C:\Users\acer\OneDrive\Masaüstü\tez\CICIOT23"
TRAIN_CSV   = os.path.join(DATA_DIR, "train", "train.csv")
TEST_CSV    = os.path.join(DATA_DIR, "test", "test.csv")
VAL_CSV     = os.path.join(DATA_DIR, "validation", "validation.csv")

N_QUBITS        = 4      # PCA hedef boyut = qubit sayisi
N_TRAIN         = 300    # Egitim ornegi (kernel O(N^2) siniri)
N_TEST          = 100    # Test ornegi
N_VAL           = 80     # Validation ornegi
KERNEL_SUBSAMPLE = 60    # Federatif client basi kernel boyutu
C_SVM           = 5.0    # SVM regularizasyon
N_FL_CLIENTS    = 3      # Federated client sayisi
N_FL_ROUNDS     = 3      # Federated tur sayisi
RANDOM_STATE    = 42

log(f"\nKonfigurasyon:")
log(f"  N_TRAIN={N_TRAIN}, N_TEST={N_TEST}, N_VAL={N_VAL}")
log(f"  N_QUBITS={N_QUBITS}, N_FL_CLIENTS={N_FL_CLIENTS}, N_FL_ROUNDS={N_FL_ROUNDS}")

# ─── 1. Veri Yukleme ─────────────────────────────────────────────────────────
section("ADIM 1: Veri Yukleme")

def load_split(path, n_sample, seed=42, label=""):
    log(f"  {label} okunuyor: {path}")
    t0 = time.time()

    # Tum dosyayi okumak yerine chunklar ile ornekle
    chunks = []
    n_benign_want  = max(10, int(n_sample * 0.20))   # %20 normal
    n_attack_want  = n_sample - n_benign_want          # %80 saldiri

    n_benign_got, n_attack_got = 0, 0
    chunksize = 50000

    for chunk in pd.read_csv(path, chunksize=chunksize):
        if 'label' not in chunk.columns:
            raise ValueError(f"'label' kolonu bulunamadi: {path}")

        benign = chunk[chunk['label'] == 'BenignTraffic']
        attack = chunk[chunk['label'] != 'BenignTraffic']

        need_b = n_benign_want - n_benign_got
        need_a = n_attack_want - n_attack_got

        if need_b > 0 and len(benign) > 0:
            take_b = benign.sample(min(need_b, len(benign)), random_state=seed)
            chunks.append(take_b)
            n_benign_got += len(take_b)

        if need_a > 0 and len(attack) > 0:
            take_a = attack.sample(min(need_a, len(attack)), random_state=seed)
            chunks.append(take_a)
            n_attack_got += len(take_a)

        if n_benign_got >= n_benign_want and n_attack_got >= n_attack_want:
            break

    df = pd.concat(chunks, ignore_index=True).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)

    # Etiket donusumu: BenignTraffic=0, diger=1
    y = (df['label'] != 'BenignTraffic').astype(int).values

    # Ozellikler: sayisal kolonlar
    X = df.drop(columns=['label']).select_dtypes(include=[np.number]).values
    X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)

    elapsed = time.time() - t0
    log(f"    OK: {X.shape}, Benign={int((y==0).sum())}, "
        f"Attack={int((y==1).sum())}, sure={elapsed:.1f}s")

    # Saldiri turlerini yaz
    attack_dist = df[df['label'] != 'BenignTraffic']['label'].value_counts()
    log(f"    Saldiri turleri (ilk 5):")
    for lbl, cnt in attack_dist.head(5).items():
        log(f"      {lbl}: {cnt}")

    return X, y

X_train, y_train = load_split(TRAIN_CSV, N_TRAIN, seed=RANDOM_STATE, label="TRAIN")
X_test,  y_test  = load_split(TEST_CSV,  N_TEST,  seed=RANDOM_STATE+1, label="TEST")
X_val,   y_val   = load_split(VAL_CSV,   N_VAL,   seed=RANDOM_STATE+2, label="VALIDATION")

log(f"\n  Toplam yuklenen:")
log(f"    Train: {X_train.shape}, attack_ratio={y_train.mean():.3f}")
log(f"    Test:  {X_test.shape},  attack_ratio={y_test.mean():.3f}")
log(f"    Val:   {X_val.shape},   attack_ratio={y_val.mean():.3f}")
log(f"    Ozellik sayisi: {X_train.shape[1]}")

# ─── 2. On Isleme: RobustScaler + PCA ───────────────────────────────────────
section("ADIM 2: On Isleme (RobustScaler + PCA -> Quantum Encoding)")

from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA

t0 = time.time()
scaler = RobustScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
X_val_sc   = scaler.transform(X_val)
log(f"  RobustScaler fit: {time.time()-t0:.2f}s")

t0 = time.time()
pca = PCA(n_components=N_QUBITS, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train_sc)
X_test_pca  = pca.transform(X_test_sc)
X_val_pca   = pca.transform(X_val_sc)
ev = pca.explained_variance_ratio_.sum()
log(f"  PCA ({X_train.shape[1]}->{ N_QUBITS}): {time.time()-t0:.2f}s")
log(f"  Aciklanan varyans: {ev:.4f} ({ev*100:.1f}%)")
log(f"  Bilesenlere gore: {[f'{r:.3f}' for r in pca.explained_variance_ratio_]}")

t0 = time.time()
mms = MinMaxScaler(feature_range=(0, np.pi))
X_train_enc = mms.fit_transform(X_train_pca)
X_test_enc  = mms.transform(X_test_pca)
X_val_enc   = mms.transform(X_val_pca)
log(f"  [0,pi] olcekleme: {time.time()-t0:.2f}s")
log(f"  Enc aralik: [{X_train_enc.min():.3f}, {X_train_enc.max():.3f}]")

# ─── 3. Quantum Kernel Devresi ───────────────────────────────────────────────
section("ADIM 3: Quantum Kernel Devresi (4-qubit IQP)")

import pennylane as qml
log(f"  PennyLane: {qml.__version__}")

dev = qml.device("default.qubit", wires=N_QUBITS)

def enc(x):
    for i in range(N_QUBITS): qml.RY(x[i], wires=i)

def ent(x):
    for i in range(N_QUBITS - 1):
        qml.IsingZZ(x[i] * x[i+1], wires=[i, i+1])
    qml.IsingZZ(x[-1] * x[0], wires=[N_QUBITS-1, 0])

@qml.qnode(dev)
def kernel_circuit(x1, x2):
    # U(x2)
    enc(x2); ent(x2); enc(x2); ent(x2)
    # U†(x1) — TERS SIRA
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    qml.adjoint(ent)(x1); qml.adjoint(enc)(x1)
    return qml.probs(wires=range(N_QUBITS))

# Dogruluk testi
k_self = float(kernel_circuit(X_train_enc[0], X_train_enc[0])[0])
k_diff = float(kernel_circuit(X_train_enc[0], X_train_enc[5])[0])
log(f"  K(x,x)   = {k_self:.6f}  (beklenti: ~1.0)")
log(f"  K(x0,x5) = {k_diff:.6f}  (beklenti: 0-1)")
assert k_self > 0.95, f"Kernel dogruluk hatasi: K(x,x)={k_self}"
log("  OK: Quantum kernel devresi dogru calisiyor")

def compute_kernel_matrix(X1, X2=None, label=""):
    """Kernel matrisini hesapla (simetrik veya dikdortgen)."""
    sym = (X2 is None)
    if sym: X2 = X1
    n1, n2 = len(X1), len(X2)
    K = np.zeros((n1, n2))
    total = (n1*(n1+1)//2) if sym else n1*n2
    done = 0
    t0 = time.time()
    for i in range(n1):
        j_start = i if sym else 0
        for j in range(j_start, n2):
            v = float(kernel_circuit(X1[i], X2[j])[0])
            K[i, j] = v
            if sym and i != j: K[j, i] = v
            done += 1
            if done % 100 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                remaining = (total - done) / rate
                log(f"    {label} {done}/{total} ({100*done/total:.1f}%) "
                    f"| {elapsed:.0f}s gecti | ~{remaining:.0f}s kaldi")
    elapsed = time.time() - t0
    log(f"  {label} tamamlandi: {n1}x{n2} kernel, {elapsed:.1f}s")
    return K

# ─── 4. QSVM ile Egitim ve Test ─────────────────────────────────────────────
section("ADIM 4: QSVM Egitimi (Gercek CICIoT2023 Verisi)")

from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score, recall_score, accuracy_score, confusion_matrix,
    classification_report
)

log(f"  Train kernel matrisi hesaplaniyor ({N_TRAIN}x{N_TRAIN})...")
log(f"  Tahmini sure: ~{N_TRAIN**2 * 0.012 / 60:.0f} dakika")
K_train = compute_kernel_matrix(X_train_enc, label="TRAIN-K")

log(f"\n  Test kernel matrisi hesaplaniyor ({N_TEST}x{N_TRAIN})...")
K_test  = compute_kernel_matrix(X_test_enc, X_train_enc, label="TEST-K")

log(f"\n  QSVM egitiliyor (C={C_SVM}, class_weight=balanced)...")
t0 = time.time()
svm = SVC(
    kernel='precomputed',
    C=C_SVM,
    class_weight='balanced',
    probability=True,
    random_state=RANDOM_STATE
)
svm.fit(K_train, y_train)
log(f"  Egitim suresi: {time.time()-t0:.2f}s")
log(f"  Destek vektoru sayisi: {sum(svm.n_support_)}")

# Train metrikleri
y_pred_train = svm.predict(K_train)
train_f1  = f1_score(y_train, y_pred_train, average='macro', zero_division=0)
train_rec = recall_score(y_train, y_pred_train, pos_label=1, zero_division=0)
log(f"\n  TRAIN: Macro-F1={train_f1:.4f}, Minority-Recall={train_rec:.4f}")

# Test metrikleri
y_pred_test = svm.predict(K_test)
test_f1   = f1_score(y_test, y_pred_test, average='macro', zero_division=0)
test_acc  = accuracy_score(y_test, y_pred_test)
test_rec  = recall_score(y_test, y_pred_test, pos_label=1, zero_division=0)
cm = confusion_matrix(y_test, y_pred_test)

log(f"\n  TEST SONUCLARI (CICIoT2023 Gercek Veri):")
log(f"  {'Metrik':<25} {'Deger':<10}")
log(f"  {'-'*40}")
log(f"  {'Accuracy':<25} {test_acc:.4f}")
log(f"  {'Macro-F1':<25} {test_f1:.4f}")
log(f"  {'Minority-Recall (Attack)':<25} {test_rec:.4f}")

if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    log(f"  {'False Positive Rate':<25} {fpr:.4f}")
    log(f"  {'True Positives':<25} {tp}")
    log(f"  {'False Negatives':<25} {fn}")
    log(f"  {'True Negatives':<25} {tn}")
    log(f"  {'False Positives':<25} {fp}")

log(f"\n  Classification Report:")
cr = classification_report(y_test, y_pred_test,
                            target_names=['Benign', 'Attack'],
                            zero_division=0)
log(cr)

# ─── 5. Klasik Karsilastirma ─────────────────────────────────────────────────
section("ADIM 5: Klasik Model Karsilastirmasi (Baseline)")

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC as ClassicSVC

baselines = {
    'RandomForest': RandomForestClassifier(
        n_estimators=100, class_weight='balanced', random_state=RANDOM_STATE),
    'LogisticRegression': LogisticRegression(
        class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE),
    'ClassicSVM (RBF)': ClassicSVC(
        kernel='rbf', class_weight='balanced', C=C_SVM, random_state=RANDOM_STATE),
}

log(f"  {'Model':<25} {'Accuracy':>9} {'Macro-F1':>9} {'Recall':>9} {'FPR':>8}")
log(f"  {'-'*65}")

results = {}
for name, model in baselines.items():
    t0 = time.time()
    model.fit(X_train_pca, y_train)
    y_pred = model.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    mf1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    cmb = confusion_matrix(y_test, y_pred)
    fpr = 0
    if cmb.shape == (2,2):
        tn,fp,fn,tp = cmb.ravel()
        fpr = fp/(fp+tn) if (fp+tn)>0 else 0
    results[name] = {'acc': acc, 'f1': mf1, 'recall': rec, 'fpr': fpr}
    log(f"  {name:<25} {acc:>9.4f} {mf1:>9.4f} {rec:>9.4f} {fpr:>8.4f}  ({time.time()-t0:.1f}s)")

# QSVM sonucunu ekle
results['QKSVM (Ours)'] = {
    'acc': test_acc, 'f1': test_f1, 'recall': test_rec,
    'fpr': fpr if 'fpr' in dir() else 0
}
log(f"  {'QKSVM (Ours)':<25} {test_acc:>9.4f} {test_f1:>9.4f} {test_rec:>9.4f}")

# ─── 6. Validation Degerlendirme ─────────────────────────────────────────────
section("ADIM 6: Validation Seti Degerlendirmesi")

log(f"  Validation kernel hesaplaniyor ({N_VAL}x{N_TRAIN})...")
K_val = compute_kernel_matrix(X_val_enc, X_train_enc, label="VAL-K")

y_pred_val = svm.predict(K_val)
val_f1  = f1_score(y_val, y_pred_val, average='macro', zero_division=0)
val_acc = accuracy_score(y_val, y_pred_val)
val_rec = recall_score(y_val, y_pred_val, pos_label=1, zero_division=0)

log(f"\n  VALIDATION SONUCLARI:")
log(f"  Accuracy:        {val_acc:.4f}")
log(f"  Macro-F1:        {val_f1:.4f}")
log(f"  Minority-Recall: {val_rec:.4f}")

# ─── 7. Ozet Tablo ───────────────────────────────────────────────────────────
section("OZET: Tum Sonuclar (Tez Tablosu)")

log(f"  Veri Seti: CICIoT2023 (gercek)")
log(f"  Train: {N_TRAIN} ornek, Test: {N_TEST} ornek, Val: {N_VAL} ornek")
log(f"  On isleme: RobustScaler -> PCA({X_train.shape[1]}->{N_QUBITS}) -> [0,pi]")
log(f"  Aciklanan varyans: {ev:.1%}")
log(f"\n  {'Model':<25} {'Macro-F1':>9} {'Recall':>9} {'Accuracy':>10}")
log(f"  {'-'*58}")
for name, m in results.items():
    log(f"  {name:<25} {m['f1']:>9.4f} {m['recall']:>9.4f} {m['acc']:>10.4f}")

total_time = time.time() - t_start
log(f"\n  Toplam sure: {total_time/60:.1f} dakika")
log(f"\n  Terminal ciktisi kaydedildi: terminal.txt")
log(f"\n{SEP}")
log("  PIPELINE TAMAMLANDI")
log(SEP)
