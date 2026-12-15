"""Bewertung einer Politik: Rückgabe, Regret, Pfadtrefferquote, Fehlerraten und die Konstante u der Schranke von Ross et al. (2011). Alles exakt.

Die Rückgabe wird nicht durch Stichproben geschätzt, sondern aus der fortgeschriebenen Zustandsverteilung berechnet: d_0 = Start, d_(t+1) = d_t · P_politik.
Zufällig sind in den Demos nur Labyrinth, Demonstrationen und Lernerläufe, nicht die Bewertung.

* **Rückgabe J_T(π)** = Summe über t < T der erwarteten Belohnung (ohne Abzinsung).
* **Regret** = J_T(Experte) − J_T(Lerner). Der Experte rechnet mit gamma = 0,99 und ist für T Schritte nicht exakt optimal, der Regret kann deshalb knapp unter 0 liegen.
* **Pfadtrefferquote** = Anteil der Schritte vor dem Ziel, die der Experte läuft, in denen der Lerner dieselbe Aktion wählt (erwartet, gewichtet mit den Besuchen des Experten).
* **Fehlerrate** unter der Verteilung einer Politik = erwartete Zahl falscher Aktionen (Abweichung von der Expertenaktion) je Schritt vor dem Ziel.
* **u** (Ross et al. 2011, Abschnitt 2.2): der größte Zuwachs des Rest-Ertrags durch eine einzige Abweichung vom Experten, über alle Zustände, Aktionen und Restlängen."""

from dataclasses import dataclass

import numpy as np

AUSFALL_SCHWELLE = 5.0     # Messkonvention dieser Linie: Regret über 5 heißt „Ausfall“ (der Experte erzielt im 10 x 10 Labyrinth etwa -8: 17 Schritte à -1, dann +9)


def horizont(zeilen: int, spalten: int) -> int:
    """T = 4 · (R + C): großzügig genug, dass der Experte das Ziel sicher erreicht."""
    return 4 * (zeilen + spalten)


def uebergangsmatrix(lab, politik: np.ndarray) -> np.ndarray:
    return np.einsum("sa,sat->st", politik, lab.P)


def verteilungen(lab, politik: np.ndarray, T: int) -> list:
    """Zustandsverteilungen d_0 ... d_(T-1) unter der Politik."""
    M = uebergangsmatrix(lab, politik)
    d = np.zeros(lab.n_zustaende)
    d[lab.start] = 1.0
    ausgabe = []
    for _ in range(T):
        ausgabe.append(d)
        d = d @ M
    return ausgabe


def rueckgabe(lab, politik: np.ndarray, T: int) -> float:
    r_pi = (politik * lab.R).sum(axis=1)
    return float(sum(d @ r_pi for d in verteilungen(lab, politik, T)))


def vor_dem_ziel(lab, politik: np.ndarray, T: int) -> np.ndarray:
    """Erwartete Zahl der Besuche je Zustand (Zeitschritte t < T), das Ziel ausgenommen: die Schritte vor dem Ziel."""
    besuche = np.sum(verteilungen(lab, politik, T), axis=0)
    besuche[lab.ziel] = 0.0
    return besuche


def pfadtrefferquote(lab, politik: np.ndarray, aktion_experte: np.ndarray, T: int, experte_politik: np.ndarray) -> float:
    """Gewichtet mit den Besuchen des Experten (`experte_politik` = seine einhot-Politik) vor dem Ziel."""
    besuche = vor_dem_ziel(lab, experte_politik, T)
    treffer = politik[np.arange(lab.n_zustaende), aktion_experte]
    return float(besuche @ treffer / besuche.sum())


def fehlerrate(lab, politik: np.ndarray, aktion_experte: np.ndarray, T: int, verteilung_von: np.ndarray) -> float:
    """Erwartete Fehler je Schritt vor dem Ziel unter der Verteilung der Politik `verteilung_von` (Experte: Verteilung des Experten, Lerner: eigene)."""
    besuche = vor_dem_ziel(lab, verteilung_von, T)
    fehler = 1.0 - politik[np.arange(lab.n_zustaende), aktion_experte]
    return float(besuche @ fehler / besuche.sum())


def fehler_je_schritt(lab, politik: np.ndarray, aktion_experte: np.ndarray, T: int) -> float:
    """ε im Sinne von Ross et al. (2011, Theorem 2.2): mittlerer Fehler je Zeitschritt (alle T Schritte) unter der eigenen Verteilung des Lerners;
    im absorbierenden Ziel ist jede Aktion gleich gut, es zählt als fehlerfrei."""
    fehler = 1.0 - politik[np.arange(lab.n_zustaende), aktion_experte]
    fehler[lab.ziel] = 0.0
    return float(sum(d @ fehler for d in verteilungen(lab, politik, T)) / T)


def u_experte(lab, experte_politik: np.ndarray, T: int) -> float:
    """u: größter Zuwachs des Rest-Ertrags (k Schritte übrig, k = 1 ... T) durch eine einzige Abweichung vom Experten, der danach wieder dem Experten folgt."""
    V = np.zeros(lab.n_zustaende)
    u = 0.0
    for _ in range(T):
        Q = lab.R + lab.P @ V
        V = (experte_politik * Q).sum(axis=1)
        luecke = V[:, None] - Q
        luecke[lab.ziel] = 0.0
        u = max(u, float(luecke.max()))
    return u


def pfadfehler(lab, politik: np.ndarray, aktion_experte: np.ndarray, T: int, experte_politik: np.ndarray) -> float:
    """Erwartete Zahl falscher Schritte des Lerners auf den Zuständen, die der Experte vor dem Ziel besucht (gewichtet mit seinen Besuchen).
    Genau 0, wenn der Lerner auf jedem Zustand des Expertenpfads die Expertenaktion wählt."""
    besuche = vor_dem_ziel(lab, experte_politik, T)
    return float(besuche @ (1.0 - politik[np.arange(lab.n_zustaende), aktion_experte]))


@dataclass(frozen=True)
class Bewertung:
    rueckgabe_experte: float
    rueckgabe_lerner: float
    regret: float
    pfadtreffer: float
    pfadfehler: float          # erwartete Zahl falscher Schritte auf dem Expertenpfad

    @property
    def ausfall(self) -> bool:
        return self.regret > AUSFALL_SCHWELLE

    @property
    def pfad_fehlerfrei(self) -> bool:
        return self.pfadfehler < 1e-9


def bewerte(lab, politik: np.ndarray, aktion_experte: np.ndarray, experte_politik: np.ndarray, T: int) -> Bewertung:
    j_e = rueckgabe(lab, experte_politik, T)
    j_l = rueckgabe(lab, politik, T)
    return Bewertung(j_e, j_l, j_e - j_l, pfadtrefferquote(lab, politik, aktion_experte, T, experte_politik),
                     pfadfehler(lab, politik, aktion_experte, T, experte_politik))
