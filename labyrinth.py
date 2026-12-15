"""Das gemeinsame Vehikel der Linie „Imitation Learning“: ein Lagerroboter im Labyrinth aus Regalen.

Raster R x C, Start unten links, Ziel oben rechts, vier Richtungen (Norden, Osten, Süden, Westen). Gegen ein Regal oder den Rand bleibt der Roboter stehen.
Mit der Wahrscheinlichkeit `p` rutscht er: er läuft dann mit je p/2 in eine der beiden Querrichtungen. Belohnung: -1 je Schritt, +9 beim Betreten des Ziels
(+10 für die Ankunft minus 1 für den Schritt); das Ziel ist absorbierend und gibt danach nichts mehr. Zustände sind nur die Zellen, die vom Start aus
erreichbar sind.

Das Labyrinth wird aus dem Zufalls-Seed gezogen (SplitMix64, auf jeder Plattform dieselbe Folge) und so lange neu gezogen, bis das Ziel erreichbar ist."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from vkl_rng import SplitMix64

NORD, OST, SUED, WEST = range(4)
AKTIONEN = (NORD, OST, SUED, WEST)
AKTION_NAMEN = ("Norden", "Osten", "Süden", "Westen")
AKTION_PFEILE = ("↑", "→", "↓", "←")
_SCHRITT = ((-1, 0), (0, 1), (1, 0), (0, -1))
MAX_VERSUCHE = 10000


@dataclass(frozen=True)
class Labyrinth:
    """Übergangsmodell eines Labyrinths. `zellen[s]` ist die (Zeile, Spalte) des Zustands s; P[s, a, t] die Übergangswahrscheinlichkeit; R[s, a] die
    erwartete Belohnung. Zeile 0 ist oben."""

    zeilen: int
    spalten: int
    p: float
    wand: np.ndarray            # bool, (zeilen, spalten): True = Regal
    zellen: tuple               # erreichbare Zellen (Zeile, Spalte), sortiert
    start: int
    ziel: int
    P: np.ndarray               # (S, 4, S)
    R: np.ndarray               # (S, 4)
    xy: np.ndarray              # (S, 2): (Zeile, Spalte) als Zahlen, Merkmale der Lerner

    @property
    def n_zustaende(self) -> int:
        return len(self.zellen)

    def zustand(self, zelle) -> int:
        return self.zellen.index(tuple(zelle))


def erreichbar(wand: np.ndarray, start: tuple, ziel: tuple) -> list:
    """Breitensuche vom Start über freie Zellen; sortierte Liste der erreichbaren Zellen (leer, wenn das Ziel nicht dazugehört)."""
    zeilen, spalten = wand.shape
    gesehen = {start}
    schlange = deque([start])
    while schlange:
        r, c = schlange.popleft()
        for dr, dc in _SCHRITT:
            t = (r + dr, c + dc)
            if 0 <= t[0] < zeilen and 0 <= t[1] < spalten and not wand[t] and t not in gesehen:
                gesehen.add(t)
                schlange.append(t)
    return sorted(gesehen) if ziel in gesehen else []


def aus_waenden(wand, p: float, start=None, ziel=None) -> Labyrinth:
    """Labyrinth aus einer Wandmatrix (True = Regal). Standard: Start unten links, Ziel oben rechts. Start und Ziel müssen frei und verbunden sein."""
    wand = np.array(wand, dtype=bool)
    zeilen, spalten = wand.shape
    start = (zeilen - 1, 0) if start is None else tuple(start)
    ziel = (0, spalten - 1) if ziel is None else tuple(ziel)
    zellen = erreichbar(wand, start, ziel)
    if not zellen:
        raise ValueError("Das Ziel ist vom Start aus nicht erreichbar.")
    index = {z: i for i, z in enumerate(zellen)}
    S = len(zellen)
    ziel_s = index[ziel]
    P = np.zeros((S, 4, S))
    R = np.zeros((S, 4))
    for s, (r, c) in enumerate(zellen):
        for a in AKTIONEN:
            if s == ziel_s:
                P[s, a, s] = 1.0
                continue
            for richtung, gewicht in ((a, 1.0 - p), ((a + 1) % 4, p / 2), ((a - 1) % 4, p / 2)):
                if gewicht == 0.0:
                    continue
                t = (r + _SCHRITT[richtung][0], c + _SCHRITT[richtung][1])
                if t not in index:
                    t = (r, c)                       # Regal oder Rand: stehen bleiben
                P[s, a, index[t]] += gewicht
                R[s, a] += gewicht * (9.0 if index[t] == ziel_s else -1.0)
    xy = np.array(zellen, dtype=float)
    return Labyrinth(zeilen, spalten, float(p), wand, tuple(zellen), index[start], ziel_s, P, R, xy)


def ziehe_wand(zeilen: int, spalten: int, seed: int, anteil: float) -> np.ndarray:
    """Zieht Regale mit dem gegebenen Anteil aus dem Zufalls-Seed und wiederholt, bis das Ziel erreichbar ist (Start und Ziel bleiben frei)."""
    rng = SplitMix64(seed)
    start, ziel = (zeilen - 1, 0), (0, spalten - 1)
    for _ in range(MAX_VERSUCHE):
        wand = np.array([[rng.random() < anteil for _c in range(spalten)] for _r in range(zeilen)])
        wand[start] = wand[ziel] = False
        if erreichbar(wand, start, ziel):
            return wand
    raise RuntimeError("Kein erreichbares Labyrinth gefunden (Regalanteil zu hoch).")


def neues_labyrinth(zeilen: int, spalten: int, seed: int, anteil: float, p: float) -> Labyrinth:
    return aus_waenden(ziehe_wand(zeilen, spalten, seed, anteil), p)


def lauf(lab: Labyrinth, politik: np.ndarray, T: int, rng: SplitMix64) -> list:
    """Ein Lauf des Roboters bis zum Ziel oder höchstens T Schritte; Politik (S, 4) = Wahrscheinlichkeit je Aktion. Rückgabe: Liste (Zustand, Aktion)."""
    s, spur = lab.start, []
    for _ in range(T):
        if s == lab.ziel:
            break
        a = rng.choice(politik[s])
        spur.append((s, a))
        s = rng.choice(lab.P[s, a])
    return spur
