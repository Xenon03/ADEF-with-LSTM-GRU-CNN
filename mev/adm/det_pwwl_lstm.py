# -*- coding: utf-8 -*-
"""
Wrapper ADEF: det_pwwl_lstm.py

===============================================================================
1. SCOPO GENERALE DEL FILE
===============================================================================
Questo file implementa un wrapper ADEF per un detector di anomaly detection
basato su reti neurali LSTM (Long Short-Term Memory), utilizzando come backend
la classe `LongShortTermMemory` definita nel modulo `mev.adm.pwwl.lstm`.

Il wrapper ha il compito di adattare il backend LSTM all'interfaccia e alle
aspettative del framework ADEF, occupandosi di tutte le fasi che non riguardano
direttamente l'architettura neurale:
- gestione dell'I/O e dei formati dati,
- preprocessing (imputazione e normalizzazione),
- split train/validation senza data leakage,
- calibrazione della soglia di anomalia θ,
- allineamento temporale degli output window-wise,
- produzione delle colonne `stat`, `score` e `result`.

===============================================================================
2. IMPORT E CONFIGURAZIONE AMBIENTE
===============================================================================
Il file inizia disabilitando esplicitamente l'uso della GPU tramite la variabile
d'ambiente `CUDA_VISIBLE_DEVICES=-1`. Questa scelta evita problemi di inizializzazione
CUDA in ambienti privi di GPU (VM, CI, server di test) e rende il comportamento
più portabile e riproducibile.

Vengono poi importate le librerie principali:
- NumPy e Pandas per la gestione dei dati numerici e tabellari,
- TensorFlow per garantire coerenza con il backend Keras,
- Det_Generic come classe base richiesta da ADEF,
- LongShortTermMemory come backend reale del modello LSTM.

===============================================================================
3. FUNZIONI DI UTILITÀ
===============================================================================

3.1 _cfg_get
Funzione di accesso robusto alla configurazione.
Gestisce il caso in cui `cfg` sia un dizionario, un oggetto con metodo `.get`
o un mapping custom. In caso di errore o chiave mancante, restituisce un valore
di default.

3.2 _first_df_in
Estrae un DataFrame da un input eterogeneo. ADEF può passare direttamente un
DataFrame oppure un dizionario contenente uno o più DataFrame (train, test,
attack, ecc.). Centralizzare questa logica riduce l'accoppiamento con ADEF.

3.3 _split_train_val
Esegue lo split train/validation dei dati.
La modalità predefinita è `chronological`, che preserva l'ordine temporale ed
evita data leakage. È disponibile anche una modalità `random` per test controllati.

3.4 _impute_median_fit
Calcola i valori di imputazione come mediana per ciascuna feature.
La mediana è robusta agli outlier ed è stimata esclusivamente sul training set
per evitare data leakage.

3.5 _impute_apply
Applica l'imputazione sostituendo valori NaN o inf con i valori calcolati in fase
di training.

3.6 _safe_quantile
Calcola un quantile in modo robusto ignorando valori non finiti. È utilizzata per
calibrare la soglia di anomalia θ sugli score di validazione o, in fallback, di training.

3.7 _smooth_window
Applica uno smoothing temporale alle decisioni binarie. Un campione è considerato
anomalo se almeno un'anomalia è presente in una finestra temporale precedente di
ampiezza `window`.

3.8 _align_to_series
Allinea decisioni binarie calcolate su finestre temporali alla serie originale
per-campione. Gestisce diverse convenzioni di lunghezza dell'output prodotte dai
backend basati su history.

3.9 _align_stat_to_series
Allinea score continui alla serie originale. Il warm-up iniziale viene riempito
con 0.0 per evitare problemi negli evaluator ROC/AUC che non gestiscono correttamente
i NaN.

3.10 _fingerprint_for_fit
Genera un fingerprint (hash MD5) basato su dati e iperparametri rilevanti.
Serve a riutilizzare modelli già addestrati nella stessa esecuzione, riducendo
tempi computazionali in grid-search o esperimenti ripetuti.

===============================================================================
4. CLASSE Det_PWWL_LSTM
===============================================================================

4.1 Inizializzazione
Il costruttore inizializza la classe base Det_Generic, il logger e una cache
interna per i modelli addestrati (_fit_cache).

4.2 create
Crea la struttura persistente del modello richiesta da ADEF. Questa struttura
contiene il detector addestrato, le feature utilizzate, i parametri di preprocessing,
gli score di validazione e training e la soglia θ.

4.3 _pick_features
Seleziona le feature da utilizzare secondo una strategia gerarchica:
1) feature esplicitamente specificate in cfg,
2) feature tipiche di dataset ICS (temp, tc),
3) fallback su tutte le colonne numeriche valide.
Le colonne di label e output vengono escluse per evitare leakage.

4.4 _instance_errors
Riduce la matrice di errori (L x n_features) prodotta dal backend a uno score
scalare per finestra, calcolando la media sulle feature.

4.5 _format_output
Costruisce il DataFrame finale conforme ad ADEF, includendo le colonne `stat`,
`score`, `result` e `type` se mancante.

===============================================================================
5. PIPELINE DI TRAINING (adef_train)
===============================================================================
La funzione `adef_train` implementa l'intera pipeline di training:
1. Estrazione del DataFrame e selezione delle feature.
2. Lettura degli iperparametri da cfg.
3. Creazione del fingerprint per caching.
4. Split train/validation senza leakage.
5. Imputazione e scaling fittati solo sul training set.
6. Creazione e training del modello LSTM su dati finestrati.
7. Calcolo degli score su validation e training.
8. Calibrazione della soglia θ come quantile degli score.
9. Calcolo degli score e delle decisioni binarie sull'intera serie.
10. Restituzione del DataFrame di output.

===============================================================================
6. PIPELINE DI DETECTION (adef_detect)
===============================================================================
La funzione `adef_detect` utilizza un modello già addestrato per:
1. Applicare lo stesso preprocessing del training.
2. Ricalibrare la soglia θ se la configurazione cambia.
3. Calcolare lo score continuo per-campione.
4. Applicare la soglia e lo smoothing temporale.
5. Restituire il DataFrame con `stat`, `score` e `result`.

===============================================================================
7. CONSIDERAZIONI FINALI
===============================================================================
Questo wrapper garantisce:
- correttezza metodologica (assenza di data leakage),
- corretto allineamento temporale degli output,
- compatibilità con gli evaluator ADEF basati su score continui,
- riproducibilità degli esperimenti,
- robustezza in presenza di dati reali rumorosi.
===============================================================================
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# (opzionale) evita i log CUDA/cuInit in ambienti senza GPU.
# Importante: va fatto PRIMA di importare tensorflow.
# - TensorFlow, se vede device GPU "potenziali", tenta l'inizializzazione CUDA e può loggare warning/errore.
# - Impostando CUDA_VISIBLE_DEVICES=-1 forziamo TF a usare solo CPU, migliorando portabilità in VM/CI.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import tensorflow as tf  # noqa: E402

import tools.log as log
from adm_generic import Det_Generic
from mev.adm.pwwl.lstm import LongShortTermMemory


# ==========================================================
# Utils: config, data extraction, preprocessing, alignment
# ==========================================================

def _cfg_get(cfg, key, default=None):
    """
    Lettura robusta della configurazione.

    Perché serve:
    - in alcune pipeline `cfg` può essere un dict, un oggetto con metodo `.get`, o un mapping custom.
    - centralizzare la logica evita try/except ripetuti e rende più semplice gestire default.

    Semantica:
    - ritorna cfg[key] se esiste, altrimenti `default`.
    - se cfg è un oggetto con `.get`, usa quello.
    - in caso di eccezioni, ritorna `default`.
    """
    try:
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        if hasattr(cfg, "get"):
            v = cfg.get(key)
            return default if v is None else v
        return cfg[key]
    except Exception:
        return default


def _first_df_in(obj: Any) -> pd.DataFrame:
    """
    Estrae un `pd.DataFrame` da un oggetto potenzialmente eterogeneo.

    Contesto:
    - ADEF può passare direttamente un DataFrame, oppure un dict con chiavi variabili
      (train/test/attack/val/df/data/...).

    Strategia:
    - se obj è DataFrame: ritorna obj.
    - se obj è dict: cerca prima su un set di chiavi "comuni", poi scandisce i valori.
    - altrimenti: TypeError.

    Nota:
    - Questo riduce l'accoppiamento con la struttura interna dei vari step ADEF.
    """
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        for k in ("df", "data", "t_data", "a_data", "attack", "train", "test", "val", "cycle"):
            v = obj.get(k, None)
            if isinstance(v, pd.DataFrame):
                return v
        for v in obj.values():
            if isinstance(v, pd.DataFrame):
                return v
    raise TypeError(f"Expected DataFrame (or dict containing one), got {type(obj)}")


def _split_train_val(X: np.ndarray, val_split: float, mode: str = "chronological", seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split train/validation per time-series.

    Parametri:
    - X: array (n_samples, n_features).
    - val_split: frazione del dataset da usare come validation (0..0.9).
    - mode:
        - "chronological": split temporale (train = prima parte, val = ultima parte).
          È in genere la scelta corretta per time-series (evita leakage temporale).
        - "random": random split (utile per sanity check o ablation).
    - seed: seed per random split.

    Ritorna:
    - (X_train, X_val)

    Note:
    - mette un limite superiore a val_split (0.9) per evitare train vuoto.
    - garantisce almeno 1 campione in val se X ha più di 1 campione.
    """
    n = len(X)
    vs = float(val_split) if val_split is not None else 0.0
    vs = max(0.0, min(0.9, vs))
    n_val = max(1, int(round(n * vs))) if n > 1 else 1

    if mode == "random":
        rng = np.random.default_rng(int(seed))
        idx = rng.permutation(n)
        val_idx = idx[:n_val]
        tr_idx = idx[n_val:]
        # fallback se lo split produce train vuoto (caso limite)
        if tr_idx.size == 0:
            tr_idx = idx[: max(1, n - n_val)]
            val_idx = idx[max(1, n - n_val):]
        return X[tr_idx], X[val_idx]

    # chronological (default)
    if n - n_val <= 0:
        n_val = max(1, n // 2)
    return X[: n - n_val], X[n - n_val:]


def _impute_median_fit(X: np.ndarray) -> np.ndarray:
    """
    Stima dei valori di imputazione (median) per-feature.

    Perché:
    - modelli NN non gestiscono NaN/inf.
    - la median è più robusta della mean in presenza di outlier.
    - per evitare leakage, la stima va fatta SOLO sul train.

    Input:
    - X: array (n_samples, n_features) potenzialmente con NaN/inf.

    Output:
    - fill: array (n_features,) con median per feature.
      Se la median non è finita (es. colonna tutta NaN), usa 0.0.
    """
    Xf = X.astype(np.float64, copy=False)
    med = np.nanmedian(np.where(np.isfinite(Xf), Xf, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(np.float32)


def _impute_apply(X: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """
    Applica imputazione sostituendo valori non finiti con `fill`.

    Implementazione:
    - crea una copia float32,
    - identifica posizioni non finite,
    - sostituisce ogni feature con il corrispondente fill.

    Nota:
    - `np.take(fill, col_idx)` permette un'assegnazione vettoriale rapida.
    """
    Xo = X.astype(np.float32, copy=True)
    bad = ~np.isfinite(Xo)
    if bad.any():
        Xo[bad] = np.take(fill, np.where(bad)[1]).astype(np.float32)
    return Xo


def _safe_quantile(x: np.ndarray, q: float) -> float:
    """
    Calcola un quantile in modo robusto su un array con possibili NaN/inf.

    Perché:
    - np.quantile fallisce o produce risultati inattesi se ci sono NaN.
    - in AD è comune calibrare soglie come quantili degli errori.

    Comportamento:
    - filtra x mantenendo solo valori finiti,
    - se non ce ne sono, solleva errore,
    - clip di q in [0,1],
    - ritorna quantile come float.

    Nota:
    - in questo wrapper, θ = quantile_q(score_validation).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    xf = x[np.isfinite(x)]
    if xf.size == 0:
        raise RuntimeError("Cannot compute quantile: all values are non-finite.")
    q = float(np.clip(q, 0.0, 1.0))
    return float(np.quantile(xf, q))


def _smooth_window(det: np.ndarray, window: int) -> np.ndarray:
    """
    Smoothing (OR) su finestra temporale per decisioni binarie.

    Idea:
    - in contesti ICS, l'anomalia può durare più di un campione o essere rumorosa.
    - con window = w, un campione i è anomalo se esiste almeno un "1"
      negli ultimi w campioni: det[i-w+1 : i+1].

    Parametri:
    - det: array binario (0/1).
    - window:
        - <=1: no smoothing (ritorna det).
        - >1: applica OR sulla finestra.

    Nota:
    - questa funzione lavora su decisioni già binarie; non modifica gli score.
    """
    if window is None or int(window) <= 1:
        return det.astype(int)
    w = int(window)
    out = np.zeros_like(det, dtype=int)
    for i in range(len(det)):
        out[i] = 1 if det[max(0, i - w + 1): i + 1].any() else 0
    return out


def _align_to_series(n: int, history: int, arr: np.ndarray) -> np.ndarray:
    """
    Allinea array "window-wise" -> serie per-campione (int).

    Contesto:
    - i modelli con history producono output su finestre, quindi la lunghezza L non è necessariamente n.
    - diversi backend usano convenzioni diverse:
        * L = n - h + 1
        * L = n - h
        * L = n - h - 1
      (dipende da come definiscono target e finestra)

    Strategia:
    - gestisce i casi più comuni e posiziona l'array dove ha senso.
    - per gli indici senza output (warm-up), riempie con 0.

    Se L non corrisponde a nessuna convenzione nota:
    - fallback: copia gli ultimi min(n,L) valori in coda.
      (meglio avere un output che non crashare, ma se accade spesso va indagato)
    """
    arr = np.asarray(arr).reshape(-1)
    L = arr.size
    out = np.zeros(n, dtype=np.int32)

    if L == 0:
        return out
    if L == n:
        out[:] = arr.astype(np.int32)
        return out

    h = int(history)

    # Caso 1: output a partire da indice (h-1)
    if L == n - h + 1:
        start = h - 1
        take = min(L, n - start)
        out[start:start + take] = arr[:take].astype(np.int32)
        return out

    # Caso 2: output a partire da indice (h+1)
    if L == n - h - 1:
        start = h + 1
        take = min(L, n - start)
        out[start:start + take] = arr[:take].astype(np.int32)
        return out

    # Caso 3: output a partire da indice h
    if L == n - h:
        start = h
        take = min(L, n - start)
        out[start:start + take] = arr[:take].astype(np.int32)
        return out

    # Fallback: allinea in coda
    take = min(n, L)
    out[-take:] = arr[-take:].astype(np.int32)
    return out


def _align_stat_to_series(n: int, history: int, arr: np.ndarray) -> np.ndarray:
    """
    Allinea score "window-wise" -> serie per-campione (float).

    Differenze rispetto a _align_to_series:
    - output float64,
    - warm-up riempito con 0.0 (non NaN) per compatibilità con alcuni evaluator ADEF.

    Perché warm-up a 0.0:
    - alcuni evaluator ROC/AUC degradano (o filtrano male) se incontrano NaN.
    - 0.0 è un valore "neutro" tipico: se lo score è un errore, 0 indica "nessun errore".
      (In alternativa si potrebbe usare min(score), ma 0 è semplice e stabile.)
    """
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    L = arr.size
    out = np.zeros(n, dtype=np.float64)

    if L == 0:
        return out
    if L == n:
        out[:] = arr
        return out

    h = int(history)

    if L == n - h + 1:
        start = h - 1
        take = min(L, n - start)
        out[start:start + take] = arr[:take]
        return out

    if L == n - h - 1:
        start = h + 1
        take = min(L, n - start)
        out[start:start + take] = arr[:take]
        return out

    if L == n - h:
        start = h
        take = min(L, n - start)
        out[start:start + take] = arr[:take]
        return out

    take = min(n, L)
    out[-take:] = arr[-take:]
    return out


def _fingerprint_for_fit(X: np.ndarray, features: List[str], cfg: dict, extra: str = "") -> str:
    """
    Fingerprint (hash) per caching del training all'interno della stessa esecuzione.

    Perché:
    - in grid-search o run ripetuti, si può finire a riaddestrare lo stesso modello più volte.
    - un fingerprint permette di memorizzare e riutilizzare:
        * modello addestrato,
        * scaler/imputer,
        * score di calibrazione.

    Cosa include:
    - shape dei dati,
    - nomi delle feature,
    - iperparametri rilevanti (history, units, layers, epochs, batch_size, val_split, split_mode, seed),
    - contatore di valori non finiti (per cambiare fingerprint se cambiano NaN/inf),
    - un campo extra per distinguere varianti/esperimenti.

    Nota:
    - include anche un piccolo campione dei dati (head + tail) per ridurre collisioni accidentali
      senza hashare tutto il dataset (che sarebbe costoso).
    """
    items = [
        ("shape", tuple(X.shape)),
        ("features", tuple(features)),
        ("history", int(_cfg_get(cfg, "history", 50))),
        ("units", int(_cfg_get(cfg, "units", 64))),
        ("layers", int(_cfg_get(cfg, "layers", 2))),
        ("epochs", int(_cfg_get(cfg, "epochs", 10))),
        ("batch_size", int(_cfg_get(cfg, "batch_size", 32))),
        ("val_split", float(_cfg_get(cfg, "val_split", 0.2))),
        ("split_mode", str(_cfg_get(cfg, "split_mode", "chronological"))),
        ("seed", int(_cfg_get(cfg, "seed", 42))),
        ("extra", str(extra)),
        ("nonfinite_counts", tuple(np.sum(~np.isfinite(X), axis=0).tolist())),
    ]
    h = hashlib.md5()
    h.update(repr(items).encode())
    if X.size:
        head = np.ascontiguousarray(X[: min(16, len(X))])
        tail = np.ascontiguousarray(X[max(0, len(X) - 16):])
        h.update(head.tobytes())
        h.update(tail.tobytes())
    return h.hexdigest()


# ==========================================================
# Wrapper ADEF
# ==========================================================

class Det_PWWL_LSTM(Det_Generic):
    """
    Detector ADEF basato su LSTM (`LongShortTermMemory`).

    Ruolo del wrapper:
    - gestisce preprocessing (impute + scaling) senza leakage,
    - addestra il modello su finestre,
    - calibra una soglia θ tramite quantile degli errori,
    - produce output nel formato ADEF:
        * `stat` e `score` continui,
        * `result` binario,
        * `type` se mancante.

    Nota:
    - il backend `LongShortTermMemory` si occupa di:
        * creare l'architettura (`create_model`),
        * trasformare serie in finestre (`transform_to_window_data`),
        * calcolare errori (`reconstruction_errors`),
        * binarizzare con caching (`cached_detect`).
    """
    algo = "pwwl_lstm"

    def __init__(self, logger=None):
        """
        Costruttore.

        - Inizializza Det_Generic con nome algoritmo.
        - Prepara logger e cache dei fit.
        """
        super().__init__("pwwl_lstm", logger)
        self.log = logger if logger is not None else log.getLogger()
        self._fit_cache: Dict[str, Dict[str, Any]] = {}

    def create(self, cfg: dict) -> dict:
        """
        Crea lo "stato modello" persistente richiesto da ADEF.

        Contiene:
        - det: istanza del backend addestrato (LongShortTermMemory) o None,
        - features: lista colonne usate,
        - fill_values: median per imputazione,
        - scaler_mean/std: parametri z-score,
        - val_scores/train_scores: score per calibrazione soglia,
        - theta/theta_src: soglia e sua "provenienza" (quantile),
        - history: lunghezza finestra,
        - _fit_fp: fingerprint usato per caching.
        """
        return {
            "det": None,
            "features": None,
            "fill_values": None,
            "scaler_mean": None,
            "scaler_std": None,
            "val_scores": None,     # score continuo su validation (per quantile)
            "train_scores": None,   # fallback se val troppo corta
            "theta": None,
            "theta_src": None,      # ("quantile", q) oppure ("value", theta)
            "history": int(_cfg_get(cfg, "history", 50)),
            "_fit_fp": None,
        }

    def _pick_features(self, df: pd.DataFrame, cfg: dict) -> List[str]:
        """
        Seleziona le feature (colonne) da usare per il modello.

        Strategia:
        1) se cfg.features è presente e valida: usa quella (solo colonne esistenti).
        2) altrimenti prova colonne tipiche di dataset ICS: ("temp", "tc").
        3) fallback: tutte le colonne numeriche esclusi metadati/label/output.

        Nota:
        - esclude colonne come time/index/label/type/result/stat per non "barare" o rompere scaling.
        """
        cfg_feats = _cfg_get(cfg, "features", None)
        if isinstance(cfg_feats, (list, tuple)) and cfg_feats:
            feats = [c for c in cfg_feats if c in df.columns]
            if feats:
                return feats

        preferred = [c for c in ("temp", "tc") if c in df.columns]
        if preferred:
            return preferred

        blacklist = {"time", "index", "label", "type", "result", "stat"}
        numeric_cols = [c for c in df.columns if c not in blacklist and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise RuntimeError("[PWWL_LSTM] No numeric feature columns found.")
        return numeric_cols

    @staticmethod
    def _instance_errors(err_mat: np.ndarray) -> np.ndarray:
        """
        Converte una matrice di errori (L x n_features) in uno score per-finestra (L,).

        Scelta:
        - usa la media sulle feature per ottenere un solo valore per finestra/campione.

        Input:
        - err_mat:
            - shape (L,) oppure (L, n_features) oppure varianti equivalenti.

        Output:
        - score: shape (L,)
        """
        e = np.asarray(err_mat, dtype=np.float64)
        if e.ndim == 1:
            return e
        return np.nanmean(e, axis=1)

    def _format_output(self, df: pd.DataFrame, stat_w: np.ndarray, det_bool: np.ndarray, history: int) -> pd.DataFrame:
        """
        Compone l'output finale conforme a ADEF.

        Colonne create:
        - stat: score continuo per-campione (allineato; warm-up = 0.0).
        - score: alias di stat (alcuni evaluator cercano esplicitamente "score").
        - result: decisione binaria (0/1), allineata e con warm-up = 0.
        - type: se manca, viene aggiunta a 0 (alcune pipeline la richiedono).

        Parametri:
        - stat_w: score window-wise (lunghezza L).
        - det_bool: decisioni binarie window-wise (lunghezza L).
        - history: finestra usata per l'allineamento.
        """
        out = df.copy()
        out["stat"] = _align_stat_to_series(len(out), int(history), stat_w)
        out["score"] = out["stat"]   # alias per compatibilità evaluator
        out["result"] = _align_to_series(len(out), int(history), det_bool.astype(int))

        if "type" not in out.columns:
            out.insert(len(out.columns) - 1, "type", 0)
        return out

    # ----------------------------
    # ADEF entry points
    # ----------------------------

    def adef_train(self, cycle, cfg: dict, model: dict) -> pd.DataFrame:
        """
        Entry-point ADEF: training + output sul ciclo fornito.

        Passi principali:
        1) Estrae df e seleziona feature.
        2) Legge iperparametri da cfg.
        3) Crea fingerprint per caching e (se non cached) addestra:
            - split train/val,
            - imputazione median fit su train,
            - scaling z-score fit su train,
            - training LSTM su dati finestrati.
        4) Calcola score su validation e train (per calibrazione soglia).
        5) Calibra theta come quantile q (se q cambia, ricalcola).
        6) Calcola score e decisioni su tutta la serie e restituisce DataFrame output.

        Nota:
        - anche se theta è calcolata su val/train, la detection finale è eseguita sull'intera serie del ciclo.
        """
        df = _first_df_in(cycle)
        features = self._pick_features(df, cfg)

        # ----------------------------
        # Lettura parametri da cfg
        # ----------------------------
        history = int(_cfg_get(cfg, "history", 50))
        units = int(_cfg_get(cfg, "units", 64))
        layers_n = int(_cfg_get(cfg, "layers", 2))
        optimizer = str(_cfg_get(cfg, "optimizer", "adam"))
        activation = str(_cfg_get(cfg, "activation", "tanh"))
        epochs = int(_cfg_get(cfg, "epochs", 10))
        batch_size = int(_cfg_get(cfg, "batch_size", 32))
        val_split = float(_cfg_get(cfg, "val_split", 0.2))
        split_mode = str(_cfg_get(cfg, "split_mode", "chronological"))
        seed = int(_cfg_get(cfg, "seed", 42))
        window = int(_cfg_get(cfg, "window", 1))
        tf_verbose = int(_cfg_get(cfg, "tf_verbose", 0))
        eval_bs = int(_cfg_get(cfg, "eval_batch_size", 4096))

        # Soglia: trattiamo threshold come quantile degli score (default 0.9995)
        q = float(_cfg_get(cfg, "threshold", _cfg_get(cfg, "threshold_quantile", 0.9995)))
        theta_src = ("quantile", float(np.clip(q, 0.0, 1.0)))

        # Seeds per riproducibilità (split random, init pesi, ecc.)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        # Dati grezzi (senza imputazione/scaling)
        X_raw = df[features].to_numpy(dtype=np.float32)

        # Fingerprint per caching fit (utile in grid-search)
        fit_fp = _fingerprint_for_fit(X_raw, features, cfg, extra="lstm|impute=median|scale=zscore|stat")
        force_retrain = bool(_cfg_get(cfg, "force_retrain", False))
        cached = self._fit_cache.get(fit_fp) if (not force_retrain) else None

        # ----------------------------
        # Training (se non cached)
        # ----------------------------
        if cached is None:
            # Split train/validation
            X_tr, X_val = _split_train_val(X_raw, val_split, split_mode, seed)

            # Leakage fix: imputazione stimata SOLO su train
            fill = _impute_median_fit(X_tr)
            X_tr = _impute_apply(X_tr, fill)
            X_val = _impute_apply(X_val, fill)

            # Scaling fit SOLO su train
            mu = X_tr.mean(axis=0).astype(np.float32)
            sigma = X_tr.std(axis=0).astype(np.float32)
            sigma = np.where(sigma > 0, sigma, 1.0).astype(np.float32)

            X_tr_s = ((X_tr - mu) / sigma).astype(np.float32)
            X_val_s = ((X_val - mu) / sigma).astype(np.float32)

            # Crea backend LSTM
            det = LongShortTermMemory(
                nI=X_tr_s.shape[1],
                units=units,
                history=history,
                layers=layers_n,
                optimizer=optimizer,
                activation=activation,
                verbose=0,
            )
            det.create_model()

            # Windowing (input/target) secondo implementazione backend
            X_tr_w, Y_tr_w = det.transform_to_window_data(X_tr_s, X_tr_s)
            X_val_w, Y_val_w = det.transform_to_window_data(X_val_s, X_val_s)

            # Log di debug utili per diagnosi
            self.log.debug(
                f"[PWWL_LSTM] training start | X={X_tr_s.shape} feat={len(features)} history={history} "
                f"units={units} layers={layers_n} epochs={epochs} bs={batch_size} val={X_val_s.shape} q={q}"
            )
            self.log.debug(f"[PWWL_LSTM] windowed | train_windows={len(X_tr_w)} val_windows={len(X_val_w)}")

            # Fit Keras
            det.inner.fit(
                X_tr_w, Y_tr_w,
                validation_data=(X_val_w, Y_val_w),
                epochs=epochs,
                batch_size=min(batch_size, max(1, len(X_tr_w))),
                verbose=int(tf_verbose),
            )

            # Calcolo score (errori) su val e train per calibrazione theta
            val_err = det.reconstruction_errors(X_val_s, batches=True, eval_batch_size=eval_bs)
            val_scores = self._instance_errors(val_err)
            val_scores = np.where(np.isfinite(val_scores), val_scores, np.nan)

            train_err = det.reconstruction_errors(X_tr_s, batches=True, eval_batch_size=eval_bs)
            train_scores = self._instance_errors(train_err)
            train_scores = np.where(np.isfinite(train_scores), train_scores, np.nan)

            # Cache del fit (riutilizzabile nella stessa esecuzione)
            self._fit_cache[fit_fp] = dict(
                det=det,
                features=features,
                fill_values=fill,
                scaler_mean=mu,
                scaler_std=sigma,
                val_scores=val_scores,
                train_scores=train_scores,
                history=history,
            )

        # ----------------------------
        # Materializza cache -> model (persistente per ADEF)
        # ----------------------------
        cached = self._fit_cache[fit_fp]
        det = cached["det"]

        model["det"] = det
        model["features"] = cached["features"]
        model["fill_values"] = cached["fill_values"]
        model["scaler_mean"] = cached["scaler_mean"]
        model["scaler_std"] = cached["scaler_std"]
        model["val_scores"] = cached["val_scores"]
        model["train_scores"] = cached.get("train_scores")
        model["history"] = cached["history"]
        model["_fit_fp"] = fit_fp

        # ----------------------------
        # Calibrazione theta
        # ----------------------------
        scores_for_theta = model["val_scores"]
        # Se validation troppo corta / quasi tutta NaN, fallback su train_scores
        if np.isfinite(scores_for_theta).sum() < 50:
            scores_for_theta = model.get("train_scores", scores_for_theta)

        # Ricalibra theta se q cambia o se theta non è valido
        if model.get("theta_src") != theta_src or model.get("theta") is None or not np.isfinite(float(model["theta"])):
            theta = _safe_quantile(scores_for_theta, q)
            model["theta"] = float(theta)
            model["theta_src"] = theta_src
        else:
            theta = float(model["theta"])

        # ----------------------------
        # Score + detection sull'intera serie
        # ----------------------------
        # Applica imputazione + scaling con parametri fittati sul train
        X_all = _impute_apply(df[features].to_numpy(dtype=np.float32), model["fill_values"])
        X_all = ((X_all - model["scaler_mean"]) / model["scaler_std"]).astype(np.float32)

        # Errori su tutta la serie
        err_all = det.reconstruction_errors(X_all, batches=True, eval_batch_size=eval_bs)
        scores_all = self._instance_errors(err_all)

        # stat window-wise (float): mantieni NaN dove non finito, poi verrà allineato con warm-up=0.0
        stat_w = np.where(np.isfinite(scores_all), scores_all, np.nan)

        # detection window-wise (bool): i non finiti diventano inf per essere sicuramente sopra soglia
        det_bool = det.cached_detect(
            np.where(np.isfinite(scores_all), scores_all, np.inf),
            float(theta),
            window=window,
        )
        det_bool = np.asarray(det_bool, dtype=int).reshape(-1)

        self.log.debug(f"[PWWL_LSTM] calibrated | q={q} theta={theta:.6g} flagged={det_bool.mean()*100:.2f}%")

        # Output DataFrame con stat/score/result allineati
        return self._format_output(df, stat_w, det_bool, history)

    def adef_detect(self, a_data, cfg: dict, model: dict) -> pd.DataFrame:
        """
        Entry-point ADEF: inference/detect su dati nuovi.

        Presupposti:
        - `adef_train` è stato chiamato prima: model contiene det, fill_values, scaler_mean/std, val_scores, theta.
        - se la soglia (q) cambia, theta viene ricalcolata usando val_scores/train_scores salvati.

        Passi:
        1) Estrae df e recupera feature e parametri di preprocessing.
        2) Applica imputazione + scaling.
        3) Calcola `stat` (score) come errore medio.
        4) Applica soglia θ + smoothing window -> `result`.
        5) Restituisce DataFrame con stat/score/result.
        """
        df = _first_df_in(a_data)
        history = int(model.get("history", _cfg_get(cfg, "history", 50)))
        window = int(_cfg_get(cfg, "window", 1))
        eval_bs = int(_cfg_get(cfg, "eval_batch_size", 4096))

        q = float(_cfg_get(cfg, "threshold", _cfg_get(cfg, "threshold_quantile", 0.9995)))
        theta_src = ("quantile", float(np.clip(q, 0.0, 1.0)))

        det = model.get("det", None)
        if det is None:
            raise RuntimeError("[PWWL_LSTM] Missing trained detector in model['det'].")

        # Feature (preferisci quelle del training)
        features = model.get("features") or self._pick_features(df, cfg)

        # Imputer
        fill = model.get("fill_values")
        if fill is None:
            # Per default NON rifittiamo su detection (evita leakage / risultati non confrontabili).
            allow_refit = bool(_cfg_get(cfg, "allow_refit_imputer", False))
            if not allow_refit:
                raise RuntimeError("[PWWL_LSTM] Missing fill_values in model; refusing to refit on detection data.")
            self.log.warning("[PWWL_LSTM] fill_values missing; refitting on detection data (may affect results).")
            fill = _impute_median_fit(df[features].to_numpy(dtype=np.float32))
            model["fill_values"] = fill

        # Scaler
        mu = model.get("scaler_mean")
        sigma = model.get("scaler_std")
        if mu is None or sigma is None:
            raise RuntimeError("[PWWL_LSTM] Missing scaler_mean/std in model; cannot run detect consistently.")

        # Score per calibrazione soglia
        val_scores = model.get("val_scores")
        if val_scores is None:
            raise RuntimeError("[PWWL_LSTM] Missing val_scores; cannot calibrate threshold.")

        # Ricalibra theta se q cambia o theta non valido
        if model.get("theta_src") != theta_src or model.get("theta") is None or not np.isfinite(float(model["theta"])):
            scores_for_theta = val_scores
            train_scores = model.get("train_scores")
            if train_scores is not None and np.isfinite(scores_for_theta).sum() < 50:
                scores_for_theta = train_scores
            theta = _safe_quantile(scores_for_theta, q)
            model["theta"] = float(theta)
            model["theta_src"] = theta_src
        else:
            theta = float(model["theta"])

        # Preprocessing: imputazione + scaling
        X = _impute_apply(df[features].to_numpy(dtype=np.float32), fill)
        X = ((X - mu) / sigma).astype(np.float32)

        # Score (errori)
        err = det.reconstruction_errors(X, batches=True, eval_batch_size=eval_bs)
        scores = self._instance_errors(err)
        stat_w = np.where(np.isfinite(scores), scores, np.nan)

        # Decisione binaria window-wise (+ smoothing)
        det_bool = det.cached_detect(
            np.where(np.isfinite(scores), scores, np.inf),
            float(theta),
            window=window,
        )
        det_bool = np.asarray(det_bool, dtype=int).reshape(-1)
        det_bool = _smooth_window(det_bool, window)

        self.log.debug(f"[PWWL_LSTM] detect | theta={float(theta):.6g} flagged={det_bool.mean()*100:.2f}%")

        return self._format_output(df, stat_w, det_bool, history)


# Alias richiesto da alcune configurazioni ADEF
pwwl_lstm = Det_PWWL_LSTM
