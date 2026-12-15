import os, io, sys, glob, time, warnings, logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'; os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['TF_DETERMINISTIC_OPS'] = '1'
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc, roc_auc_score, f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix
from cryptography.fernet import Fernet, InvalidToken      # Fernet = AES-128-CBC + HMAC-SHA256 + timestamp
_dn = os.open(os.devnull, os.O_WRONLY); _old = os.dup(2); os.dup2(_dn, 2)      # hide TF startup banner
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
finally:
    os.dup2(_old, 2)
logging.getLogger('tensorflow').setLevel(logging.ERROR)
try: tf.config.experimental.enable_op_determinism()
except Exception: pass
warnings.filterwarnings('ignore'); sns.set_theme(style='whitegrid')

# ===== 1. Find the data (two Kaggle datasets: pacer-private-dataset + steps-tracker-dataset) =====
DATASETS = ['pacer-private-dataset', 'steps-tracker-dataset']
def load_dataset(slug):
    fs = sorted(f for f in glob.glob('/kaggle/input/**/*', recursive=True)
                if slug in f and f.lower().endswith(('.xlsx', '.xls', '.csv')))
    assert fs, f"Dataset '{slug}' not found. Click '+ Add Input' and add it"
    print(slug, '->', fs)
    return pd.concat([pd.read_csv(f) if f.lower().endswith('.csv') else pd.read_excel(f) for f in fs], ignore_index=True)

parts = [load_dataset(s) for s in DATASETS]
for s, p in zip(DATASETS, parts): print(s, p.shape, '| columns:', list(p.columns))
NEEDED = ['Date','Steps','Calories','Distance(meters)','ActiveTime(seconds)','DataSource']

# --- steps-tracker-dataset: rename + convert units to match the pacer format ---
st = parts[1].rename(columns={'date':'Date', 'steps':'Steps', 'calories_burned':'Calories'})
st['Distance(meters)']    = st['distance_km'] * 1000      # km -> meters
st['ActiveTime(seconds)'] = st['active_minutes'] * 60     # minutes -> seconds
st['DataSource']          = 'tracker'                     # no source column in this dataset
st = st.drop(columns=['distance_km', 'active_minutes', 'sleep_hours', 'water_intake_liters', 'mood'])
parts[1] = st

# --- drop anything not needed from both, and force the same column order ---
parts = [p.drop(columns=[c for c in p.columns if c not in NEEDED])[NEEDED] for p in parts]

# --- both datasets must now be identical in structure ---
assert all(list(p.columns) == NEEDED for p in parts), "column mismatch between datasets"
for s, p in zip(DATASETS, parts): print(s, p.shape, '| columns:', list(p.columns))

# --- parse dates per dataset (they use different formats) ---
def parse_dates(s, name):
    s = s.astype(str).str.strip()
    if s.str.match(r'^\d{4}-\d{2}-\d{2}').all():             # ISO: 2026-11-30
        return pd.to_datetime(s)
    a = s.str.extract(r'^(\d+)/(\d+)/')                       # 08/10/2022 style
    a = a.astype(float)
    if (a[0] > 12).any():   dayfirst = True                   # e.g. 25/10/2022 -> day first
    elif (a[1] > 12).any(): dayfirst = False                  # e.g. 10/25/2022 -> month first
    else:
        dayfirst = True                                       # ambiguous: assume day/month/year
        print(f'WARNING {name}: dates are ambiguous, assuming day/month/year')
    print(f'{name}: dayfirst={dayfirst}')
    return pd.to_datetime(s, dayfirst=dayfirst)

for s, p in zip(DATASETS, parts): p['Date'] = parse_dates(p['Date'], s)
for s, p in zip(DATASETS, parts): print(s, 'dates:', p.Date.min().date(), '->', p.Date.max().date())

src = pd.concat(parts, ignore_index=True)
print(src.shape, '| columns:', list(src.columns)); display(src.head())

# ===== 2. Fernet encryption (symmetric: the same secret key encrypts and decrypts) =====
KEY = Fernet.generate_key()        # in real life: share this secret key safely, never hard-code it
fernet = Fernet(KEY)

def entropy(b):  # Shannon entropy, bits per byte (8 = looks random)
    p = np.bincount(np.frombuffer(b, np.uint8), minlength=256) / len(b); p = p[p > 0]
    return float(-(p*np.log2(p)).sum())

# ===== 3. Data prep + models (shared by both pipelines) =====
# Data is DAILY (one row per day): Date, Steps, Calories, Distance(meters), ActiveTime(seconds), DataSource.
# Task: from the previous L days, predict the activity level of the next day (Low / Medium / High).
L, NAMES, SEEDS, SPLIT = 5, ['Low','Medium','High'], [0, 1, 2], 0.7
LOW_MAX, MED_MAX = 2500, 7000        # steps/day: Low <= 2500 < Medium <= 7000 < High

def prepare(df):
    df = df.copy(); df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True).rename(columns={'Distance(meters)':'Distance','ActiveTime(seconds)':'ActiveTime'})
    df['GapBefore'] = df.Date.diff().dt.days.fillna(1).sub(1).clip(lower=0)             # missing days since previous record
    lvl = df.Steps.map(lambda s: 0 if s <= LOW_MAX else (1 if s <= MED_MAX else 2)).values
    F = df[['Steps','Calories','Distance','ActiveTime','GapBefore']].apply(np.log1p)
    F['isPhone'] = (df.DataSource.astype(str).str.lower() == 'phone').astype(float)
    d = df.Date.dt.dayofweek; F['ds'], F['dc'] = np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7)
    X = np.stack([F.values[i:i+L] for i in range(len(F)-L)]); y = lvl[L:]
    cut = int(len(X)*SPLIT); sc = StandardScaler().fit(X[:cut].reshape(-1, X.shape[2]))
    sc_ = lambda A: sc.transform(A.reshape(-1, A.shape[2])).reshape(A.shape)
    return sc_(X[:cut]), sc_(X[cut:]), y[:cut], y[cut:]

def build_cnn(n_feat):
    m = keras.Sequential([layers.Input((L, n_feat)), layers.Conv1D(16,3,padding='same',activation='relu'),
        layers.Conv1D(32,3,padding='same',activation='relu'), layers.GlobalMaxPooling1D(), layers.Dropout(0.3),
        layers.Dense(16,activation='relu'), layers.Dense(3,activation='softmax')])
    m.compile('adam','sparse_categorical_crossentropy',metrics=['accuracy']); return m

def _train_all(df):
    Xtr, Xte, ytr, yte = prepare(df); probs, hists = {}, {}
    for seed in SEEDS:
        rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=1, n_jobs=-1, random_state=seed).fit(Xtr.reshape(len(Xtr),-1), ytr)
        P = np.zeros((len(Xte), 3)); P[:, rf.classes_] = rf.predict_proba(Xte.reshape(len(Xte),-1))   # safe if a class is missing in train
        probs[('Random Forest', seed)] = P
        keras.utils.set_random_seed(seed); v = max(int(len(Xtr)*0.8), 1); m = build_cnn(Xtr.shape[2])
        hists[seed] = m.fit(Xtr[:v], ytr[:v], validation_data=(Xtr[v:], ytr[v:]), epochs=80, batch_size=8, verbose=0,
                            callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
        probs[('1D CNN', seed)] = m(Xte, training=False).numpy()
    return probs, yte, hists

from contextlib import contextmanager
@contextmanager
def quiet_stderr():                      # hides TensorFlow's C++ 'NodeDef ... use_unbounded_threadpool' spam
    dn = os.open(os.devnull, os.O_WRONLY); old = os.dup(2); os.dup2(dn, 2)
    try: yield
    finally: os.dup2(old, 2); os.close(dn); os.close(old)
def train_all(df):
    with quiet_stderr(): return _train_all(df)

def safe_auc(y, P):                       # macro one-vs-rest AUC over the classes that exist in the test set (tiny dataset)
    a = []
    for i in range(3):
        yi = (y == i).astype(int)
        if 0 < yi.sum() < len(yi): a.append(roc_auc_score(yi, P[:, i]))
    return float(np.mean(a)) if a else np.nan

# ===== 4. WITHOUT FERNET: data stays in plain form =====
t0 = time.perf_counter(); probs_plain, yte, hists_plain = train_all(src); t_plain = time.perf_counter() - t0
print('Class counts in test set (Low, Medium, High):', np.bincount(yte, minlength=3), '| test samples:', len(yte))

# ===== 5. WITH FERNET: client encrypts the data -> server decrypts, trains -> encrypted predictions come back =====
plain_bytes = src.to_csv(index=False).encode()                       # what the client wants to upload
t0 = time.perf_counter(); token = fernet.encrypt(plain_bytes); t_enc = time.perf_counter() - t0
t0 = time.perf_counter(); server_got = Fernet(KEY).decrypt(token); t_dec = time.perf_counter() - t0
assert server_got == plain_bytes
server_df = pd.read_csv(io.BytesIO(server_got), parse_dates=['Date'])
t0 = time.perf_counter(); probs_srv, yte_srv, hists_enc = train_all(server_df); t_enc_train = time.perf_counter() - t0
buf = io.BytesIO(); np.savez(buf, yte=yte_srv, **{f'{m}|{s}': P for (m, s), P in probs_srv.items()})
reply = Fernet(KEY).encrypt(buf.getvalue())                          # predictions are encrypted on the way back
back = np.load(io.BytesIO(fernet.decrypt(reply)))
probs_enc = {(k.split('|')[0], int(k.split('|')[1])): back[k] for k in back.files if k != 'yte'}
assert np.array_equal(back['yte'], yte)

# ===== 6. BEFORE vs AFTER: what an eavesdropper sees =====
print(f"plaintext {len(plain_bytes):,} B -> Fernet token {len(token):,} B (base64 text, includes IV, timestamp and HMAC)\n")
print('BEFORE (plaintext, first 3 lines):'); print('\n'.join(plain_bytes.decode().splitlines()[:3]))
print('\nAFTER  (Fernet token, first 120 characters):'); print(token[:120].decode() + ' ...')
raw_tok = __import__('base64').urlsafe_b64decode(token)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a, b, t, c in [(ax[0], plain_bytes, 'Before: plaintext', '#9aa5b1'), (ax[1], raw_tok, 'After: Fernet ciphertext', '#e4572e')]:
    a.bar(range(256), np.bincount(np.frombuffer(b, np.uint8), minlength=256), color=c, width=1)
    a.set(title=f'{t}  |  entropy {entropy(b):.2f} bits/byte', xlabel='byte value', ylabel='count')
plt.tight_layout(); plt.show()

# security checks
bad = bytearray(token); bad[60] = ord('A') if bad[60] != ord('A') else ord('B')                    # change one character
try: Fernet(KEY).decrypt(bytes(bad)); print('!! tampering NOT detected')
except InvalidToken: print('Tampered token -> rejected (HMAC mismatch)')
try: Fernet(Fernet.generate_key()).decrypt(token); print('!! wrong key accepted')
except InvalidToken: print('Wrong key -> cannot decrypt')
time.sleep(2)
try: Fernet(KEY).decrypt(token, ttl=1); print('!! expired token accepted')
except InvalidToken: print('Token older than its time-to-live -> rejected (replay protection)')
print(f"Overhead: encrypt {t_enc*1e3:.1f} ms | decrypt {t_dec*1e3:.1f} ms  (training took {t_plain:.0f}s without Fernet vs {t_enc_train:.0f}s with Fernet)")

# ===== 7. Metrics: without Fernet vs with Fernet =====
rows = []
for var, PR in [('Without Fernet', probs_plain), ('With Fernet', probs_enc)]:
    for (mdl, seed), P in PR.items():
        p = P.argmax(1)
        rows.append(dict(Model=mdl, Variant=var, Seed=seed, Accuracy=accuracy_score(yte,p), BalancedAcc=balanced_accuracy_score(yte,p),
                         MacroF1=f1_score(yte,p,average='macro'), ROC_AUC=safe_auc(yte,P)))
res = pd.DataFrame(rows); M = ['Accuracy','BalancedAcc','MacroF1','ROC_AUC']
display(res.groupby(['Model','Variant'])[M].agg(['mean','std']).round(3))
avg = res.groupby(['Model','Variant'])[M].mean().reset_index()
g = sns.catplot(data=avg.melt(['Model','Variant'], var_name='Metric', value_name='Score'), x='Metric', y='Score', hue='Variant',
                col='Model', kind='bar', palette=['#9aa5b1','#e4572e'], height=3.8, aspect=1.2)
for a in g.axes.flat:
    for c in a.containers: a.bar_label(c, fmt='%.3f', fontsize=8)
g.set(ylim=(0,1)); g.figure.suptitle('Test metrics: without Fernet vs with Fernet', y=1.04); plt.show()
same = all(np.allclose(probs_plain[k], probs_enc[k], atol=1e-6) for k in probs_plain)
print('Predictions identical with and without Fernet:', same, '(encryption is lossless, it protects the data and does not change the model)')

# confusion matrices + ROC (seed 0)
combos = [('Random Forest','Without Fernet',probs_plain),('Random Forest','With Fernet',probs_enc),('1D CNN','Without Fernet',probs_plain),('1D CNN','With Fernet',probs_enc)]
fig, axes = plt.subplots(2, 2, figsize=(9,7))
for a, (mdl, var, PR) in zip(axes.flat, combos):
    sns.heatmap(confusion_matrix(yte, PR[(mdl,0)].argmax(1), labels=[0,1,2]), annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=NAMES, yticklabels=NAMES, ax=a); a.set(title=f'{mdl} - {var}', xlabel='predicted', ylabel='true')
plt.tight_layout(); plt.show()
Yb = label_binarize(yte, classes=[0,1,2]); cols = ['#4c78a8','#f58518','#54a24b']
fig, axes = plt.subplots(2, 2, figsize=(10,8))
for a, (mdl, var, PR) in zip(axes.flat, combos):
    P = PR[(mdl,0)]
    for i, n in enumerate(NAMES):
        if 0 < Yb[:,i].sum() < len(Yb):                      # skip a class that is absent from the small test set
            f, t, _ = roc_curve(Yb[:,i], P[:,i]); a.plot(f, t, color=cols[i], label=f'{n} (AUC {auc(f,t):.2f})')
    a.plot([0,1],[0,1],'k--',lw=.8); a.set(title=f'{mdl} - {var} | macro AUC {safe_auc(yte,P):.2f}',
        xlabel='False positive rate', ylabel='True positive rate'); a.legend(loc='lower right', fontsize=8)
plt.tight_layout(); plt.show()

# CNN training curves
fig, ax = plt.subplots(1, 2, figsize=(10,3.5))
for var, H, c in [('Without Fernet', hists_plain, '#9aa5b1'), ('With Fernet', hists_enc, '#e4572e')]:
    h = H[0].history
    ax[0].plot(h['loss'], color=c, label=f'{var} train'); ax[0].plot(h['val_loss'], color=c, ls='--', label=f'{var} val')
    ax[1].plot(h['accuracy'], color=c, label=f'{var} train'); ax[1].plot(h['val_accuracy'], color=c, ls='--', label=f'{var} val')
ax[0].set(title='Loss', xlabel='epoch'); ax[1].set(title='Accuracy', xlabel='epoch'); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.show()