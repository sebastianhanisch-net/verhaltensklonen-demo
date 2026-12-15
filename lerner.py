"""Die Lerner: drei kleine Regeln, die aus Zustand-Aktion-Paaren des Experten eine Politik machen (nur numpy, kein neuronales Netz).

* **Tabelle:** je gesehenem Zustand die häufigste Aktion der Demonstrationen (bei Gleichstand die mit dem kleinsten Index); in einem nie gesehenen Zustand
  wählt sie jede der vier Aktionen mit Wahrscheinlichkeit 1/4.
* **1-NN:** in einem nie gesehenen Zustand die Politik des nächsten gesehenen Zustands (Manhattan-Abstand der Zellen, bei Gleichstand der mit dem kleinsten
  Zustandsindex); gesehene Zustände wie die Tabelle.
* **Baum:** flacher Entscheidungsbaum der Tiefe 1 bis 8 auf den Merkmalen Zeile und Spalte; jede Aufteilung minimiert die gewichtete Gini-Unreinheit
  (bei Gleichstand gilt die erste: Merkmal Zeile vor Spalte, kleinere Schwelle zuerst); ein Blatt gibt seine häufigste Aktion.

Eine Politik ist eine Matrix (S, 4): Wahrscheinlichkeit je Aktion in jedem Zustand."""

import numpy as np

ARTEN = ("Tabelle", "1-NN", "Baum")
TIEFE_MIN, TIEFE_MAX = 1, 8


def _gini(markierungen: np.ndarray) -> float:
    if len(markierungen) == 0:
        return 0.0
    anteil = np.bincount(markierungen, minlength=4) / len(markierungen)
    return float(1.0 - (anteil ** 2).sum())


def baum_anpassen(X: np.ndarray, y: np.ndarray, tiefe: int):
    """Gierig gebauter Gini-Baum. Knoten: ("blatt", Aktion) oder ("knoten", Merkmal, Schwelle, links, rechts); links gilt x[Merkmal] <= Schwelle."""

    def bauen(idx: np.ndarray, rest: int):
        lab = y[idx]
        mehrheit = int(np.argmax(np.bincount(lab, minlength=4)))
        if rest == 0 or _gini(lab) == 0.0:
            return ("blatt", mehrheit)
        beste = None
        for f in (0, 1):
            for schwelle in np.unique(X[idx, f])[:-1]:
                links = idx[X[idx, f] <= schwelle]
                rechts = idx[X[idx, f] > schwelle]
                punkte = (len(links) * _gini(y[links]) + len(rechts) * _gini(y[rechts])) / len(idx)
                if beste is None or punkte < beste[0] - 1e-12:
                    beste = (punkte, f, float(schwelle), links, rechts)
        if beste is None:
            return ("blatt", mehrheit)
        _, f, schwelle, links, rechts = beste
        return ("knoten", f, schwelle, bauen(links, rest - 1), bauen(rechts, rest - 1))

    return bauen(np.arange(len(y)), tiefe)


def baum_vorhersage(baum, x) -> int:
    knoten = baum
    while knoten[0] == "knoten":
        knoten = knoten[3] if x[knoten[1]] <= knoten[2] else knoten[4]
    return knoten[1]


def baum_blaetter(baum) -> int:
    return 1 if baum[0] == "blatt" else baum_blaetter(baum[3]) + baum_blaetter(baum[4])


def _einhot(aktionen) -> np.ndarray:
    m = np.zeros((len(aktionen), 4))
    m[np.arange(len(aktionen)), aktionen] = 1.0
    return m


def lerne(lab, daten: list, art: str, tiefe: int = 3) -> np.ndarray:
    """Politik (S, 4) des Lerners `art` ("Tabelle", "1-NN", "Baum") aus den Paaren `daten` = [(Zustand, Aktion), ...]. Ohne Daten wählt jede Regel gleichverteilt."""
    S = lab.n_zustaende
    gleich = np.full((S, 4), 0.25)
    if not daten:
        return gleich
    if art == "Baum":
        X = lab.xy[[s for s, _a in daten]]
        y = np.array([a for _s, a in daten])
        baum = baum_anpassen(X, y, tiefe)
        return _einhot([baum_vorhersage(baum, lab.xy[s]) for s in range(S)])
    zaehler = np.zeros((S, 4))
    for s, a in daten:
        zaehler[s, a] += 1
    gesehen = zaehler.sum(axis=1) > 0
    politik = gleich.copy()
    politik[gesehen] = _einhot(zaehler[gesehen].argmax(axis=1))
    if art == "1-NN":
        idx = np.flatnonzero(gesehen)
        for s in range(S):
            if not gesehen[s]:
                abstand = np.abs(lab.xy[idx] - lab.xy[s]).sum(axis=1)
                politik[s] = politik[idx[int(np.argmin(abstand))]]
    elif art != "Tabelle":
        raise ValueError(f"Unbekannter Lerner: {art}")
    return politik
