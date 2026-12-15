"""Orakel-Tests: jede Kernroutine gegen einen anderen Rechenweg (ORACLE-PLAYBOOK §5, DEMO-PLAYBOOK §12).

* Rückgabe, Pfadtrefferquote und Fehlerzahl: Aufzählung aller Pfade (Dynamik aus Wandmatrix und Geometrie neu hergeleitet, nicht aus `lab.P`) und unabhängige Monte-Carlo-Simulation.
* Experte: Bellman-Residuum, Policy Iteration mit exakten linearen Gleichungssystemen, Aufzählung aller deterministischen Politiken im Mini-Labyrinth.
* Lerner: Tabelle reproduziert den Experten auf gesehenen Feldern, erste Baumaufteilung gegen vollständige Schwellensuche in reinem Python, Blattzahl.
* u: Rückwärtsrechnung gegen Rekursion mit Zwischenspeicher.
Alle Tests laufen in wenigen Sekunden."""

import itertools
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest

import bewertung as B
from experte import GAMMA, bellman_residuum, einhot, experten_politik, value_iteration
from labyrinth import AKTIONEN, neues_labyrinth, aus_waenden, lauf
from lerner import baum_anpassen, baum_blaetter, lerne
from vkl_rng import SplitMix64

SCHRITT = ((-1, 0), (0, 1), (1, 0), (0, -1))


def nachfolger(lab, zelle, a):
    """Unabhängig von lab.P: Liste (Wahrscheinlichkeit, nächste Zelle, Belohnung) für Aktion a auf `zelle` (Rutschen: je p/2 in eine Querrichtung)."""
    ziel = lab.zellen[lab.ziel]
    if zelle == ziel:
        return [(1.0, zelle, 0.0)]
    ausgang = []
    for richtung, w in ((a, 1 - lab.p), ((a + 1) % 4, lab.p / 2), ((a + 3) % 4, lab.p / 2)):
        if w == 0:
            continue
        r, c = zelle[0] + SCHRITT[richtung][0], zelle[1] + SCHRITT[richtung][1]
        frei = 0 <= r < lab.zeilen and 0 <= c < lab.spalten and not lab.wand[r, c]
        ziel_zelle = (r, c) if frei else zelle
        ausgang.append((w, ziel_zelle, 9.0 if ziel_zelle == ziel else -1.0))
    return ausgang


def kleines_labyrinth(p):
    wand = np.zeros((3, 3), dtype=bool)
    wand[1, 1] = True
    return aus_waenden(wand, p)


def zufalls_politik(S, seed):
    rng = np.random.default_rng(seed)
    m = rng.random((S, 4)) + 0.05
    return m / m.sum(axis=1, keepdims=True)


# --- Rückgabe und Pfadgrößen --------------------------------------------------------------------------------------------------------------------

def aufzaehlung(lab, politik, aktion_experte, T):
    """Alle Pfade bis T Schritte mit ihrer Wahrscheinlichkeit: erwartete Rückgabe, erwartete Zahl der Schritte vor dem Ziel und davon die erwartete Zahl der Treffer."""
    index = {z: i for i, z in enumerate(lab.zellen)}
    ziel = lab.zellen[lab.ziel]

    def rek(zelle, t):
        if t == T or zelle == ziel:
            return 0.0, 0.0, 0.0
        s = index[zelle]
        rueck = schritte = treffer = 0.0
        for a in AKTIONEN:
            pa = politik[s, a]
            if pa == 0.0:
                continue
            for w, nxt, r in nachfolger(lab, zelle, a):
                fr, fs, ft = rek(nxt, t + 1)
                rueck += pa * w * (r + fr)
                schritte += pa * w * (1 + fs)
                treffer += pa * w * ((1 if a == aktion_experte[s] else 0) + ft)
        return rueck, schritte, treffer

    return rek(lab.zellen[lab.start], 0)


@pytest.mark.parametrize("p", [0.0, 0.2])
def test_rueckgabe_gegen_pfadaufzaehlung(p):
    lab = kleines_labyrinth(p)
    T = 5
    for seed in range(3):
        politik = zufalls_politik(lab.n_zustaende, seed)
        a_exp = experten_politik(lab)
        rueck, _schritte, _treffer = aufzaehlung(lab, politik, a_exp, T)
        assert B.rueckgabe(lab, politik, T) == pytest.approx(rueck, abs=1e-9)


def test_pfadtrefferquote_und_pfadfehler_gegen_pfadaufzaehlung():
    """Der Experte läuft (Pfadaufzählung unter seiner eigenen Politik), der Lerner wird auf seinen Schritten gewogen: Treffer / Schritte vor dem Ziel."""
    lab = kleines_labyrinth(0.2)
    T = 5
    a_exp = experten_politik(lab)
    pe = einhot(a_exp)
    for seed in range(3):
        pl = zufalls_politik(lab.n_zustaende, 10 + seed)
        # Gewicht je Zustand aus der Aufzählung unter dem Experten: Zustand für Zustand die erwartete Zahl der Besuche vor dem Ziel
        index = {z: i for i, z in enumerate(lab.zellen)}
        ziel = lab.zellen[lab.ziel]
        besuche = Counter()

        def rek(zelle, t, wahrscheinlichkeit):
            if t == T or zelle == ziel:
                return
            s = index[zelle]
            besuche[s] += wahrscheinlichkeit
            for w, nxt, _r in nachfolger(lab, zelle, int(a_exp[s])):
                rek(nxt, t + 1, wahrscheinlichkeit * w)

        rek(lab.zellen[lab.start], 0, 1.0)
        gesamt = sum(besuche.values())
        treffer = sum(w * pl[s, a_exp[s]] for s, w in besuche.items())
        assert B.pfadtrefferquote(lab, pl, a_exp, T, pe) == pytest.approx(treffer / gesamt, abs=1e-12)
        assert B.pfadfehler(lab, pl, a_exp, T, pe) == pytest.approx(gesamt - treffer, abs=1e-12)


def monte_carlo(lab, politik, T, laeufe, seed):
    """Unabhängige Simulation mit numpy (nicht mit der SplitMix64-Quelle der Demo): Mittel und Standardfehler der Rückgabe."""
    rng = np.random.default_rng(seed)
    index = {z: i for i, z in enumerate(lab.zellen)}
    ziel = lab.zellen[lab.ziel]
    summen = np.zeros(laeufe)
    for k in range(laeufe):
        zelle, summe = lab.zellen[lab.start], 0.0
        for _ in range(T):
            if zelle == ziel:
                break
            a = rng.choice(4, p=politik[index[zelle]])
            ausgang = nachfolger(lab, zelle, a)
            j = rng.choice(len(ausgang), p=[w for w, _n, _r in ausgang])
            _w, zelle, r = ausgang[j]
            summe += r
        summen[k] = summe
    return summen.mean(), summen.std(ddof=1) / np.sqrt(laeufe)


def test_rueckgabe_gegen_monte_carlo():
    lab = neues_labyrinth(5, 5, 7, 0.2, 0.1)
    T = B.horizont(5, 5)
    politik = zufalls_politik(lab.n_zustaende, 99)
    mittel, fehler = monte_carlo(lab, politik, T, 4000, 5)
    assert abs(mittel - B.rueckgabe(lab, politik, T)) < 4 * fehler


# --- Experte ---------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_experte_erfuellt_die_bellman_gleichung(seed):
    lab = neues_labyrinth(8, 8, seed, 0.22, 0.1)
    V, _a, _n = value_iteration(lab.P, lab.R)
    assert bellman_residuum(lab.P, lab.R, V) < 1e-9


def politik_wert(lab, a_je_zustand):
    """Abgezinster Wert einer deterministischen Politik aus dem linearen Gleichungssystem (I - gamma P_pi) V = r_pi."""
    S = lab.n_zustaende
    idx = np.arange(S)
    P_pi = lab.P[idx, a_je_zustand]
    r_pi = lab.R[idx, a_je_zustand]
    return np.linalg.solve(np.eye(S) - GAMMA * P_pi, r_pi)


@pytest.mark.parametrize("p", [0.0, 0.2])
def test_experte_ist_besser_als_jede_andere_politik_im_mini_labyrinth(p):
    """2 x 2 ohne Regal: 4 Felder, das Ziel absorbiert, also 4^3 = 64 Politiken auf den drei übrigen Feldern."""
    lab = aus_waenden(np.zeros((2, 2), dtype=bool), p)
    V_exp = politik_wert(lab, experten_politik(lab))
    ziel = lab.ziel
    ueberall = [s for s in range(lab.n_zustaende) if s != ziel]
    for wahl in itertools.product(AKTIONEN, repeat=len(ueberall)):
        a = np.zeros(lab.n_zustaende, dtype=int)
        a[ueberall] = wahl
        assert np.all(V_exp >= politik_wert(lab, a) - 1e-8)


def test_value_iteration_gegen_policy_iteration():
    lab = neues_labyrinth(6, 6, 3, 0.22, 0.1)
    V, _a, _n = value_iteration(lab.P, lab.R)
    S = lab.n_zustaende
    a = np.zeros(S, dtype=int)
    for _ in range(100):
        V_pi = politik_wert(lab, a)
        neu = (lab.R + GAMMA * (lab.P @ V_pi)).argmax(axis=1)
        if np.array_equal(neu, a):
            break
        a = neu
    assert V == pytest.approx(V_pi, abs=1e-6)


# --- Lerner ----------------------------------------------------------------------------------------------------------------------------------

def demonstrationen(lab, seed, laeufe):
    a = experten_politik(lab)
    rng = SplitMix64(seed)
    daten = []
    for _ in range(laeufe):
        daten += lauf(lab, einhot(a), B.horizont(lab.zeilen, lab.spalten), rng)
    return a, daten


@pytest.mark.parametrize("p", [0.0, 0.1])
def test_tabelle_reproduziert_den_experten_auf_gesehenen_feldern(p):
    lab = neues_labyrinth(8, 8, 4, 0.22, p)
    a, daten = demonstrationen(lab, 3, 3)
    pol = lerne(lab, daten, "Tabelle")
    for s in {s for s, _a in daten}:
        assert np.argmax(pol[s]) == a[s] and pol[s].max() == 1.0


def beste_aufteilung(X, y):
    """Reine Python-Schwellensuche: kleinste gewichtete Gini-Unreinheit über alle Merkmale und Schwellen (ohne numpy, ohne Gleichstandsregel)."""
    def gini(werte):
        n = len(werte)
        return 0.0 if n == 0 else 1 - sum((c / n) ** 2 for c in Counter(werte).values())

    n = len(y)
    beste = None
    for f in (0, 1):
        for schwelle in sorted({x[f] for x in X})[:-1]:
            links = [yy for x, yy in zip(X, y) if x[f] <= schwelle]
            rechts = [yy for x, yy in zip(X, y) if x[f] > schwelle]
            wert = (len(links) * gini(links) + len(rechts) * gini(rechts)) / n
            beste = wert if beste is None else min(beste, wert)
    return beste


def test_erste_baumaufteilung_ist_die_beste_der_vollstaendigen_schwellensuche():
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(4, 30))
        X = rng.integers(0, 8, size=(n, 2)).astype(float)
        y = rng.integers(0, 4, size=n)
        baum = baum_anpassen(X, y, 1)
        if baum[0] == "blatt":
            assert len(set(y.tolist())) == 1 or beste_aufteilung(X.tolist(), y.tolist()) is None   # Blatt nur bei reinen Daten oder identischen Merkmalen
            continue
        _, f, schwelle, _l, _r = baum
        links = [int(yy) for x, yy in zip(X, y) if x[f] <= schwelle]
        rechts = [int(yy) for x, yy in zip(X, y) if x[f] > schwelle]

        def gini(w):
            return 0.0 if not w else 1 - sum((c / len(w)) ** 2 for c in Counter(w).values())

        wert = (len(links) * gini(links) + len(rechts) * gini(rechts)) / n
        assert wert == pytest.approx(beste_aufteilung(X.tolist(), y.tolist()), abs=1e-12)


def test_baum_blaetter_mit_echten_demonstrationen():
    lab = neues_labyrinth(10, 10, 2, 0.22, 0.1)
    _a, daten = demonstrationen(lab, 9, 5)
    X = lab.xy[[s for s, _x in daten]]
    y = np.array([x for _s, x in daten])
    for tiefe in range(1, 9):
        assert baum_blaetter(baum_anpassen(X, y, tiefe)) <= 2 ** tiefe


# --- u ----------------------------------------------------------------------------------------------------------------------------------------

def test_u_gegen_rekursion():
    lab = kleines_labyrinth(0.2)
    T = 5
    pe = einhot(experten_politik(lab))
    index = {z: i for i, z in enumerate(lab.zellen)}
    a_exp = experten_politik(lab)

    @lru_cache(maxsize=None)
    def q(k, zelle, a):
        """Rest-Ertrag mit k Schritten übrig: Aktion a jetzt, danach der Experte."""
        if zelle == lab.zellen[lab.ziel]:
            return 0.0
        return sum(w * (r + (v(k - 1, nxt) if k > 1 else 0.0)) for w, nxt, r in nachfolger(lab, zelle, a))

    @lru_cache(maxsize=None)
    def v(k, zelle):
        return q(k, zelle, int(a_exp[index[zelle]]))

    u = max(v(k, z) - q(k, z, a) for k in range(1, T + 1) for z in lab.zellen if z != lab.zellen[lab.ziel] for a in AKTIONEN)
    assert B.u_experte(lab, pe, T) == pytest.approx(max(u, 0.0), abs=1e-9)
