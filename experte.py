"""Der Experte: Value Iteration auf dem bekannten Modell (Bellman 1957), Abzinsung gamma = 0,99, stationär und deterministisch.

Dieselbe Rechenregel wie in `value-iteration-demo` (Q = R + gamma · P·V, V = max_a Q, gierige Politik mit festem Gleichstand), aber eine eigene, eigenständige Datei
und nicht deren Kopie. Gleichstand: unter allen Aktionen, deren Q höchstens GLEICHSTAND unter dem Maximum liegt, gilt die mit dem kleinsten Index
(Norden vor Osten vor Süden vor Westen). Der Experte ist für den endlichen Horizont T nicht exakt optimal (er rechnet mit gamma, die Messung ohne);
sein Regret gegen sich selbst ist 0, gegen einen Lerner kann er knapp unter 0 liegen."""

import numpy as np

GAMMA = 0.99
TOLERANZ = 1e-10
GLEICHSTAND = 1e-6
MAX_ITERATIONEN = 20000


def q_werte(P: np.ndarray, R: np.ndarray, V: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Q(s, a) = R(s, a) + gamma · Summe_t P(s, a, t) · V(t)."""
    return R + gamma * (P @ V)


def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = GAMMA, toleranz: float = TOLERANZ):
    """Rückgabe: V*, gierige Politik als Aktionsindex je Zustand, Zahl der Sweeps."""
    V = np.zeros(P.shape[0])
    for sweeps in range(1, MAX_ITERATIONEN + 1):
        neu = q_werte(P, R, V, gamma).max(axis=1)
        delta = float(np.abs(neu - V).max())
        V = neu
        if delta < toleranz:
            break
    Q = q_werte(P, R, V, gamma)
    politik = (Q >= Q.max(axis=1, keepdims=True) - GLEICHSTAND).argmax(axis=1)
    return V, politik, sweeps


def experten_politik(lab) -> np.ndarray:
    """Aktionsindex a*(s) des Experten für jeden Zustand des Labyrinths."""
    return value_iteration(lab.P, lab.R)[1]


def bellman_residuum(P: np.ndarray, R: np.ndarray, V: np.ndarray, gamma: float = GAMMA) -> float:
    """Größte Abweichung von V = max_a (R + gamma · P·V): null genau bei der optimalen Bewertung."""
    return float(np.abs(q_werte(P, R, V, gamma).max(axis=1) - V).max())


def einhot(aktionen: np.ndarray, n_aktionen: int = 4) -> np.ndarray:
    """Deterministische Politik (S, 4) aus einem Aktionsindex je Zustand."""
    m = np.zeros((len(aktionen), n_aktionen))
    m[np.arange(len(aktionen)), aktionen] = 1.0
    return m
