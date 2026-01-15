# -*- coding: utf-8 -*-
"""
Wrapper ADEF: det_pwwl_gru.py

===============================================================================
1. SCOPO GENERALE DEL FILE
===============================================================================
Questo file implementa un wrapper ADEF per il modello di anomaly detection basato
su GRU (Gated Recurrent Unit). Il wrapper ha il compito di adattare il backend
`GatedRecurrentUnit` all'interfaccia e alle aspettative del framework ADEF,
occupandosi di tutte le fasi non direttamente legate alla rete neurale:
- gestione dell'I/O,
- preprocessing dei dati,
- split train/validation,
- calibrazione della soglia di anomalia,
- allineamento temporale degli output,
- produzione delle colonne `stat`, `score` e `result`.

Il backend GRU non viene modificato né replicato: il wrapper lo utilizza come
componente black-box per il training e il calcolo degli errori di ricostruzione.

===============================================================================
2. IMPORT E CONFIGURAZIONE
===============================================================================
- `from __future__ import annotations`:
  abilita l'uso di type hint forward-compatible.
- Import di librerie standard (`hashlib`, `typing`) per hashing e annotazioni.
- Import di NumPy e Pandas per gestione dati numerici e DataFrame.
- Import di TensorFlow per garantire coerenza con il backend Keras.
- Import di `Det_Generic`: classe base richiesta da ADEF.
- Import di `GatedRecurrentUnit`: backend reale del modello GRU.

===============================================================================
3. FUNZIONI DI UTILITÀ
===============================================================================

3.1 _cfg_get
Questa funzione legge un parametro di configurazione in modo robusto.
Serve a gestire il fatto che `cfg` possa essere:
- un dizionario,
- un oggetto con metodo `.get`,
- un mapping personalizzato ADEF.
In caso di errore o chiave mancante, restituisce un valore di default.

3.2 _first_df_in
Estrae un `pd.DataFrame` da un input che può essere:
- direttamente un DataFrame,
- un dizionario contenente uno o più DataFrame.
Questo riduce l'accoppiamento con il formato interno di ADEF.

3.3 _split_train_val
Divide i dati in training e validation.
- Modalità `chronological`: mantiene l'ordine temporale (default).
- Modalità `random`: usata solo per test o ablation.
La funzione garantisce che il training set non sia vuoto.

3.4 _impute_median_fit
Calcola la mediana per ciascuna feature sul dataset di training.
La mediana è scelta per robustezza agli outlier.
I valori non finiti vengono sostituiti con 0.0.

3.5 _impute_apply
Applica l'imputazione sostituendo NaN o inf con i valori calcolati in precedenza.

3.6 _safe_quantile
Calcola un quantile in modo robusto ignorando NaN e inf.
È usata per calibrare la soglia θ sugli errori di ricostruzione.

3.7 _smooth_window
Applica uno smoothing temporale alle decisioni binarie.
Un campione viene marcato anomalo se almeno un'anomalia è presente
nella finestra temporale precedente di ampiezza `window`.

3.8 _align_to_series
Allinea decisioni window-wise alla serie originale.
Gestisce i casi più comuni (n - h + 1 e n - h - 1).
In caso di mismatch non previsto, solleva un errore.

3.9 _align_stat_to_series
Allinea gli score continui alla serie originale.
Il warm-up viene riempito con 0.0 per evitare problemi negli evaluator ADEF.

3.10 _fingerprint_for_fit
Genera un hash MD5 basato su:
- forma dei dati,
- feature utilizzate,
- iperparametri principali,
- un sottoinsieme dei dati (head e tail).
Serve per riutilizzare modelli già addestrati nella stessa esecuzione.

===============================================================================
4. CLASSE Det_PWWL_GRU
===============================================================================

4.1 Inizializzazione
Il costruttore chiama `Det_Generic` e inizializza:
- il logger,
- una cache interna dei training (`_fit_cache`).

4.2 create
Crea la struttura persistente del modello richiesta da ADEF.
Questa struttura contiene:
- il detector addestrato,
- le feature usate,
- i parametri di preprocessing,
- gli score di validation,
- la soglia θ e la sua origine,
- la lunghezza della finestra temporale.

4.3 _pick_features
Seleziona le colonne da usare come input:
1. feature esplicitamente specificate in cfg,
2. feature tipiche ICS (`temp`, `tc`),
3. fallback su tutte le colonne numeriche.
Esclude colonne di label o output per evitare leakage.

4.4 _instance_errors
Riduce la matrice degli errori (L x n_features) a uno score scalare (L,)
calcolando la media sugli assi delle feature.

4.5 _format_output
Costruisce il DataFrame finale conforme ad ADEF:
- `stat`: score continuo allineato,
- `score`: alias di `stat`,
- `result`: decisione binaria,
- `type`: colonna aggiunta se mancante.

===============================================================================
5. PIPELINE DI TRAINING (adef_train)
===============================================================================
La funzione `adef_train` implementa l'intera pipeline di training:
1. Estrazione del DataFrame.
2. Selezione delle feature.
3. Lettura degli iperparametri.
4. Impostazione dei seed per riproducibilità.
5. Creazione del fingerprint per caching.
6. Split train/validation.
7. Imputazione e scaling fittati solo sul train.
8. Creazione e training del backend GRU.
9. Calcolo degli errori di ricostruzione su validation.
10. Calibrazione della soglia θ (quantile o valore fisso).
11. Calcolo score e decisioni sull'intera serie.
12. Restituzione del DataFrame di output.

===============================================================================
6. PIPELINE DI DETECTION (adef_detect)
===============================================================================
La funzione `adef_detect` utilizza un modello già addestrato per:
1. Applicare lo stesso preprocessing del training.
2. Ricalibrare θ se la configurazione è cambiata.
3. Calcolare lo score continuo.
4. Applicare la soglia e lo smoothing.
5. Restituire il DataFrame con `stat`, `score` e `result`.

===============================================================================
7. CONSIDERAZIONI FINALI
===============================================================================
Questo wrapper garantisce:
- assenza di data leakage,
- corretto allineamento temporale,
- compatibilità con gli evaluator ADEF,
- riproducibilità degli esperimenti,
- robustezza contro configurazioni errate.
===============================================================================
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

import tools.log as log
from adm_generic import Det_Generic

from mev.adm.pwwl.gru import GatedRecurrentUnit


# ==========================================================
# Utils: config, data extraction, preprocessing, alignment
# ==========================================================

def _cfg_get(cfg, key, default=None):
    """
    Lettura robusta della configurazione.

    Perché serve:
    - in alcune pipeline `cfg` può essere un dict, un oggetto con metodo `.get`, o un mapping custom.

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
    - se obj è DataFrame: ritorna obj.
    - se obj è dict: cerca prima su un set di chiavi “comuni”, poi scandisce i valori.
    - altrimenti: TypeError.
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


def _split_train_val(
    X: np.ndarray,
    val_split: float,
    mode: str = "chronological",
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split train/validation per time-series.

    Parametri:
    - X: array (n_samples, n_features).
    - val_split: frazione del dataset da usare come validation (0..0.9).
    - mode:
        - "chronological": split temporale (train = prima parte, val = ultima parte).
        - "random": random split (utile per sanity check o ablation).
    - seed: seed per random split.

    Ritorna:
    - (X_train, X_val)

    Note:
    - limita val_split a 0.9 per evitare train vuoto.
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
    - la median è robusta rispetto a outlier.

    Nota metodologica:
    - per evitare leakage, la stima dovrebbe essere fatta SOLO sul train.
      In questo wrapper, l’imputazione viene fittata sul train e poi applicata anche al val/detect.

    Output:
    - fill: array (n_features,) con median per feature; se non finita, sostituisce con 0.0.
    """
    Xf = X.astype(np.float64, copy=False)
    med = np.nanmedian(np.where(np.isfinite(Xf), Xf, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(np.float32)


def _impute_apply(X: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """
    Applica imputazione sostituendo valori non finiti con `fill`.

    Implementazione:
    - copia float32,
    - individua posizioni non finite,
    - sostituisce per-colonna con il rispettivo valore di fill.
    """
    Xo = X.astype(np.float32, copy=True)
    bad = ~np.isfinite(Xo)
    if bad.any():
        Xo[bad] = np.take(fill, np.where(bad)[1]).astype(np.float32)
    return Xo


def _safe_quantile(x: np.ndarray, q: float) -> float:
    """
    Calcola un quantile in modo robusto su un array con possibili NaN/inf.

    Comportamento:
    - filtra i valori finiti,
    - se non ce ne sono, solleva errore,
    - clip di q in [0, 1],
    - ritorna quantile come float.

    Uso:
    - calibrazione della soglia θ a partire dagli score su validation (o train fallback).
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

    Con window = w:
    - un campione i è anomalo se esiste almeno un “1” negli ultimi w campioni.

    Nota:
    - lavora su decisioni già binarie; non altera gli score continui.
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
    Allinea decisioni window-wise -> per-campione (int).

    Contesto:
    - dopo il windowing con history=h, è tipico ottenere L = n - h + 1.
    - alcuni backend/implementazioni possono produrre L = n - h - 1 (shift differente).

    Strategia:
    - gestisce i casi attesi e posiziona l’array sull’ultimo elemento della finestra.
    - warm-up viene riempito con 0.

    Nota:
    - qui si mantiene un controllo stretto: in caso di mismatch non previsto, solleva errore.
      Questo aiuta a individuare rapidamente disallineamenti sistematici.
    """
    arr = np.asarray(arr).reshape(-1).astype(np.int32)
    L = arr.size
    out = np.zeros(n, dtype=np.int32)

    if L == 0:
        return out
    if L == n:
        out[:] = arr
        return out

    h = int(history)

    # Caso 1 (standard): L = n - h + 1
    expected = n - h + 1
    if L == expected:
        start = h - 1
        out[start:start + L] = arr
        return out

    # Caso 2 (variante osservata): L = n - h - 1
    expected2 = n - h - 1
    if L == expected2:
        start = h + 1
        out[start:start + L] = arr
        return out

    raise RuntimeError(
        f"[PWWL_GRU] align mismatch: n={n}, history={h}, len(arr)={L}, "
        f"expected={expected} or {expected2} or {n}"
    )


def _align_stat_to_series(n: int, history: int, arr: np.ndarray) -> np.ndarray:
    """
    Allinea score continui window-wise -> per-campione (float).

    Scelta per compatibilità:
    - warm-up riempito con 0.0 (NO NaN) per evitare comportamenti degeneri in alcuni evaluator ADEF.

    Nota:
    - l’allineamento segue la stessa convenzione usata per `result`.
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

    expected = n - h + 1
    if L == expected:
        start = h - 1
        out[start:start + L] = arr
        return out

    expected2 = n - h - 1
    if L == expected2:
        start = h + 1
        out[start:start + L] = arr
        return out

    raise RuntimeError(
        f"[PWWL_GRU] stat align mismatch: n={n}, history={h}, len(arr)={L}, "
        f"expected={expected} or {expected2} or {n}"
    )


def _fingerprint_for_fit(X: np.ndarray, features: List[str], cfg: dict, extra: str = "") -> str:
    """
    Fingerprint (hash) per caching del training nella stessa esecuzione.

    Include:
    - shape, feature names,
    - iperparametri rilevanti (history/units/layers/epochs/batch_size/val_split/split_mode/seed),
    - un campo extra per distinguere varianti.

    Nota:
    - include anche head/tail dei dati per ridurre collisioni accidentali senza hashare l’intero dataset.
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

class Det_PWWL_GRU(Det_Generic):
    """
    Detector ADEF basato su GRU (`GatedRecurrentUnit`).

    Ruolo del wrapper:
    - gestisce preprocessing (impute + scaling) senza leakage,
    - addestra il modello su finestre,
    - calibra una soglia θ tramite quantile degli errori (oppure valore fisso),
    - produce output nel formato ADEF:
        * `stat` e `score` continui (per `type: "stat"`),
        * `result` binario,
        * `type` se mancante.

    Nota:
    - il backend `GatedRecurrentUnit` implementa i dettagli del modello e del calcolo errori.
    """
    algo = "pwwl_gru"

    def __init__(self, logger=None):
        """
        Costruttore:
        - inizializza Det_Generic con nome algoritmo,
        - prepara logger e cache dei fit.
        """
        super().__init__("pwwl_gru", logger)
        self.log = logger if logger is not None else log.getLogger()
        self._fit_cache: Dict[str, Dict[str, Any]] = {}

    def create(self, cfg: dict) -> dict:
        """
        Crea lo “stato modello” persistente richiesto da ADEF.

        Contiene:
        - det: istanza backend addestrata,
        - features: colonne usate,
        - fill_values: median per imputazione,
        - scale_mean/std: parametri z-score (fit su train),
        - val_scores: score continui su validation (per calibrare θ),
        - theta + theta_src: soglia e sorgente (quantile o valore),
        - history: lunghezza finestra,
        - _fit_fp: fingerprint del fit (per caching).
        """
        return {
            "det": None,
            "features": None,
            "fill_values": None,
            "val_scores": None,
            "theta": None,
            "history": int(_cfg_get(cfg, "history", 50)),
            "_fit_fp": None,
            "scale_mean": None,
            "scale_std": None,
            "theta_src": None,
        }

    def _pick_features(self, df: pd.DataFrame, cfg: dict) -> List[str]:
        """
        Seleziona le feature (colonne) da usare.

        Strategia:
        1) se cfg.features è presente: usa quella (filtrando colonne non presenti),
        2) altrimenti prova colonne tipiche: ("temp", "tc"),
        3) fallback: colonne numeriche escludendo metadati/label/output.

        Nota:
        - esclude label e colonne di output per evitare leakage.
        """
        cfg_feats = _cfg_get(cfg, "features", None)
        if isinstance(cfg_feats, (list, tuple)) and cfg_feats:
            feats = [c for c in cfg_feats if c in df.columns]
            if feats:
                return feats

        preferred = [c for c in ("temp", "tc") if c in df.columns]
        if preferred:
            return preferred

        blacklist = {"time", "index", "label", "type", "result", "stat", "score"}
        numeric_cols = [c for c in df.columns if c not in blacklist and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            raise RuntimeError("[PWWL_GRU] No numeric feature columns found.")
        return numeric_cols

    @staticmethod
    def _instance_errors(err_mat: np.ndarray) -> np.ndarray:
        """
        Converte una matrice di errori (L x n_features) in uno score per finestra (L,).

        Scelta:
        - media sulle feature, per ottenere uno score scalare per finestra/campione.
        """
        e = np.asarray(err_mat, dtype=np.float64)
        if e.ndim == 1:
            return e
        return np.nanmean(e, axis=1)

    def _format_output(self, df: pd.DataFrame, stat_w: np.ndarray, det_bool: np.ndarray, history: int) -> pd.DataFrame:
        """
        Compone l’output finale conforme ad ADEF.

        Colonne create:
        - stat: score continuo per-campione (allineato; warm-up = 0.0),
        - score: alias identico a stat,
        - result: decisione binaria (0/1), allineata (warm-up = 0),
        - type: se manca, viene aggiunta a 0.
        """
        out = df.copy()
        out["stat"] = _align_stat_to_series(len(out), int(history), stat_w)
        out["score"] = out["stat"]  # alias per compatibilità evaluator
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
        3) Costruisce fingerprint e (se non cached) addestra:
            - split train/val,
            - imputazione median fit su train,
            - scaling z-score fit su train,
            - training GRU su dati finestrati.
        4) Calcola score su validation per calibrare θ.
        5) Calcola score e decisioni su tutta la serie e restituisce DataFrame output.

        Nota:
        - θ può essere:
          * un valore fisso (`threshold_value`), oppure
          * un quantile degli score (`threshold_quantile` o `threshold` legacy).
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

        # Seeds per riproducibilità (split random, init pesi, ecc.)
        np.random.seed(seed)
        tf.random.set_seed(seed)

        # ----------------------------
        # Dati grezzi
        # ----------------------------
        X_raw = df[features].to_numpy(dtype=np.float32)

        # Fingerprint per caching fit (utile in grid-search)
        fit_fp = _fingerprint_for_fit(X_raw, features, cfg, extra="gru|impute=median|scale=zscore|stat")
        force_retrain = bool(_cfg_get(cfg, "force_retrain", False))
        cached = self._fit_cache.get(fit_fp) if (not force_retrain) else None

        # ----------------------------
        # Training (se non cached)
        # ----------------------------
        if cached is None:
            # Split train/validation (per time-series è raccomandato chronological)
            X_tr, X_val = _split_train_val(X_raw, val_split, split_mode, seed)

            # Controlli minimi: history richiede abbastanza campioni per generare finestre
            if len(X_tr) <= history:
                raise RuntimeError(f"[PWWL_GRU] Not enough train samples ({len(X_tr)}) for history={history}")
            if len(X_val) <= history:
                self.log.warning(
                    f"[PWWL_GRU] Very small val ({len(X_val)}) for history={history}; "
                    f"consider val_split=0 or reduce history."
                )

            # Leakage fix: fit imputazione SOLO su train
            fill = _impute_median_fit(X_tr)
            X_tr = _impute_apply(X_tr, fill)
            X_val = _impute_apply(X_val, fill)

            # Scaling z-score fit SOLO su train
            mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
            sd = X_tr.std(axis=0, keepdims=True).astype(np.float32)
            sd = np.where(sd > 1e-8, sd, 1.0).astype(np.float32)

            X_tr_s = (X_tr - mu) / sd
            X_val_s = (X_val - mu) / sd

            # Crea backend GRU
            det = GatedRecurrentUnit(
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

            # Validazioni sul windowing: 0 finestre è sintomo di mismatch history/dati
            if len(X_tr_w) == 0:
                raise RuntimeError(
                    f"[PWWL_GRU] transform_to_window_data produced 0 train windows "
                    f"(len(X_tr)={len(X_tr)}, history={history})"
                )
            if len(X_val_w) == 0:
                self.log.warning("[PWWL_GRU] 0 val windows; training without validation.")
                X_val_w = Y_val_w = None

            self.log.debug(f"[PWWL_GRU] training start | X={X_tr_s.shape} feat={len(features)} history={history} "
                           f"units={units} layers={layers_n} epochs={epochs} bs={batch_size} val={X_val_s.shape}")
            self.log.debug(f"[PWWL_GRU] windowed | train_windows={len(X_tr_w)} val_windows={0 if X_val_w is None else len(X_val_w)}")

            # Fit Keras (shuffle=False per preservare ordine temporale delle finestre)
            fit_kwargs = dict(
                epochs=epochs,
                batch_size=min(batch_size, len(X_tr_w)),
                verbose=int(tf_verbose),
                shuffle=False,
            )
            if X_val_w is not None:
                fit_kwargs["validation_data"] = (X_val_w, Y_val_w)

            det.inner.fit(X_tr_w, Y_tr_w, **fit_kwargs)

            # Score su validation per calibrazione soglia θ
            val_err = det.reconstruction_errors(X_val_s, batches=True, eval_batch_size=eval_bs)
            val_scores = self._instance_errors(val_err)
            val_scores = np.where(np.isfinite(val_scores), val_scores, np.nan)

            self.log.debug(
                f"[PWWL_GRU] stats(val) "
                f"min={np.nanmin(val_scores):.6g} p50={np.nanmedian(val_scores):.6g} "
                f"p99={np.nanpercentile(val_scores, 99):.6g} max={np.nanmax(val_scores):.6g} "
                f"n={len(X_val_s)} val_scores={len(val_scores)} history={history}"
            )

            # Cache del fit (riutilizzabile nella stessa esecuzione)
            self._fit_cache[fit_fp] = dict(
                det=det,
                features=features,
                fill_values=fill,
                val_scores=val_scores,
                history=history,
                scale_mean=mu,
                scale_std=sd,
            )

        # ----------------------------
        # Utilizza cached per ottenere attributi model
        # ----------------------------
        cached = self._fit_cache[fit_fp]
        det = cached["det"]

        model["det"] = det
        model["features"] = cached["features"]
        model["fill_values"] = cached["fill_values"]
        model["val_scores"] = cached["val_scores"]
        model["history"] = cached["history"]
        model["_fit_fp"] = fit_fp
        model["scale_mean"] = cached.get("scale_mean")
        model["scale_std"] = cached.get("scale_std")

        # ----------------------------
        # Calibrazione soglia θ (value oppure quantile)
        # ----------------------------
        thr_val = _cfg_get(cfg, "threshold_value", None)
        thr_q = _cfg_get(cfg, "threshold_quantile", None)

        # Normalizza la “sorgente” della soglia in una forma confrontabile
        if thr_val is not None:
            theta_src = ("value", float(thr_val))
        else:
            # Compatibilità legacy: se manca threshold_quantile, usa threshold come quantile
            if thr_q is None:
                thr_q = _cfg_get(cfg, "threshold", 0.9995)
            theta_src = ("quantile", float(np.clip(float(thr_q), 0.0, 1.0)))

        theta = model.get("theta", None)
        if model.get("theta_src") != theta_src or theta is None or not np.isfinite(float(theta)):
            if theta_src[0] == "value":
                theta = float(theta_src[1])
            else:
                theta = _safe_quantile(model["val_scores"], float(theta_src[1]))
            model["theta"] = float(theta)
            model["theta_src"] = theta_src

        # ----------------------------
        # Score + detection sull’intera serie del ciclo
        # ----------------------------
        X_all = df[features].to_numpy(dtype=np.float32)

        # Applica imputazione + scaling con parametri fittati sul train
        X_all = _impute_apply(X_all, model["fill_values"])
        mu = model.get("scale_mean")
        sd = model.get("scale_std")
        if mu is not None and sd is not None:
            X_all = (X_all - mu) / sd

        # Errori su tutta la serie
        err_all = det.reconstruction_errors(X_all, batches=True, eval_batch_size=eval_bs)
        scores_all = self._instance_errors(err_all)

        # stat window-wise: conserva NaN per non finiti (verranno comunque gestiti in detection)
        stat_w = np.where(np.isfinite(scores_all), scores_all, np.nan)

        # detection window-wise: non finiti -> inf per essere sicuramente sopra soglia
        det_input = np.where(np.isfinite(scores_all), scores_all, np.inf)
        det_bool = det.cached_detect(det_input, float(theta), window=window)
        det_bool = np.asarray(det_bool, dtype=int).reshape(-1)

        mode = f"{theta_src[0]}({theta_src[1]:.6g})"
        self.log.debug(f"[PWWL_GRU] calibrated | mode={mode} theta={float(theta):.6g} flagged={det_bool.mean()*100:.2f}%")

        return self._format_output(df, stat_w, det_bool, history)

    def adef_detect(self, a_data, cfg: dict, model: dict) -> pd.DataFrame:
        """
        Entry-point ADEF: inference/detect su dati nuovi.

        Presupposti:
        - `adef_train` è stato chiamato prima: model contiene det, fill_values, scale_mean/std, val_scores e theta.

        Passi:
        1) Estrae df e recupera feature e parametri di preprocessing.
        2) Ricalibra theta se la configurazione della soglia è cambiata.
        3) Applica imputazione + scaling.
        4) Calcola score (stat) come errore medio.
        5) Applica soglia θ (+ smoothing) → result.
        6) Restituisce DataFrame con stat/score/result.
        """
        df = _first_df_in(a_data)
        history = int(model.get("history", _cfg_get(cfg, "history", 50)))
        window = int(_cfg_get(cfg, "window", 1))
        eval_bs = int(_cfg_get(cfg, "eval_batch_size", 4096))

        det = model.get("det", None)
        if det is None:
            raise RuntimeError("[PWWL_GRU] Missing trained detector in model['det'].")

        # Feature: preferisci quelle del training
        features = model.get("features") or self._pick_features(df, cfg)

        # Imputer: deve essere presente (evita refit in detect per confrontabilità)
        fill = model.get("fill_values")
        if fill is None:
            raise RuntimeError("[PWWL_GRU] Missing fill_values in model; did you call adef_train?")

        # Calibrazione soglia (value oppure quantile)
        val_scores = model.get("val_scores")
        if val_scores is None:
            raise RuntimeError("[PWWL_GRU] Missing val_scores; cannot calibrate threshold.")

        thr_val = _cfg_get(cfg, "threshold_value", None)
        thr_q = _cfg_get(cfg, "threshold_quantile", None)

        if thr_val is not None:
            theta_src = ("value", float(thr_val))
        else:
            if thr_q is None:
                thr_q = _cfg_get(cfg, "threshold", 0.9995)
            theta_src = ("quantile", float(np.clip(float(thr_q), 0.0, 1.0)))

        theta = model.get("theta", None)
        if model.get("theta_src") != theta_src or theta is None or not np.isfinite(float(theta)):
            if theta_src[0] == "value":
                theta = float(theta_src[1])
            else:
                theta = _safe_quantile(val_scores, float(theta_src[1]))
            model["theta"] = float(theta)
            model["theta_src"] = theta_src

        # Preprocessing: imputazione + scaling
        X = df[features].to_numpy(dtype=np.float32)
        X = _impute_apply(X, fill)

        mu = model.get("scale_mean")
        sd = model.get("scale_std")
        if mu is not None and sd is not None:
            X = (X - mu) / sd

        # Score (errori) window-wise
        err = det.reconstruction_errors(X, batches=True, eval_batch_size=eval_bs)
        scores = self._instance_errors(err)
        stat_w = np.where(np.isfinite(scores), scores, np.nan)

        # Decisione binaria window-wise (+ smoothing)
        det_input = np.where(np.isfinite(scores), scores, np.inf)
        det_bool = det.cached_detect(det_input, float(theta), window=window)
        det_bool = np.asarray(det_bool, dtype=int).reshape(-1)
        det_bool = _smooth_window(det_bool, window)

        self.log.debug(f"[PWWL_GRU] detect | theta={float(theta):.6g} flagged={det_bool.mean()*100:.2f}%")

        return self._format_output(df, stat_w, det_bool, history)


# Alias richiesto da alcune configurazioni ADEF
pwwl_gru = Det_PWWL_GRU
