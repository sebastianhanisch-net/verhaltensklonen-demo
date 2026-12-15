"""Kern gegen Handrechnung auf dem Gang aus vier Feldern (Fixture `gang`): Modell, Experte, Lerner, Rückgabe, Regret, Pfadtrefferquote, u.

Gang: Felder 0, 1, 2, 3 in einer Zeile, Start 0, Ziel 3, Aktionen Norden 0, Osten 1, Süden 2, Westen 3 (gegen Wand bleibt der Roboter stehen)."""

import numpy as np
import pytest

import bewertung as B
from experte import GAMMA, einhot, experten_politik, q_werte, value_iteration
from labyrinth import NORD, OST, SUED, WEST, aus_waenden, erreichbar
from lerner import baum_anpassen, baum_blaetter, baum_vorhersage, lerne

T = 4


def test_modell_des_gangs_von_hand(gang):
    assert gang.zellen == ((0, 0), (0, 1), (0, 2), (0, 3)) and gang.start == 0 and gang.ziel == 3
    assert gang.P[0, OST, 1] == 1.0 and gang.R[0, OST] == -1.0           # ein Schritt nach Osten
    assert gang.P[0, WEST, 0] == 1.0 and gang.R[0, WEST] == -1.0         # gegen den Rand: stehen bleiben, trotzdem -1
    assert gang.P[2, OST, 3] == 1.0 and gang.R[2, OST] == 9.0            # Packstation betreten: +9
    assert np.all(gang.P[3, :, 3] == 1.0) and np.all(gang.R[3] == 0.0)   # Ziel absorbierend, keine weitere Belohnung
    assert np.allclose(gang.P.sum(axis=2), 1.0)


def test_experte_geht_im_gang_nach_osten(gang):
    a = experten_politik(gang)
    assert list(a[:3]) == [OST, OST, OST]
    assert a[3] == NORD                                                     # im Ziel sind alle Aktionen gleich gut: der kleinste Index


def test_value_iteration_im_gang_gegen_handwerte(gang):
    """V*(2) = 9, V*(1) = -1 + 0,99 · 9, V*(0) = -1 + 0,99 · V*(1), V*(3) = 0."""
    V, _a, _n = value_iteration(gang.P, gang.R)
    v1 = -1 + GAMMA * 9
    assert V == pytest.approx([-1 + GAMMA * v1, v1, 9.0, 0.0], abs=1e-8)
    assert q_werte(gang.P, gang.R, V)[0, WEST] == pytest.approx(-1 + GAMMA * V[0], abs=1e-12)


def test_rueckgabe_des_experten_ist_7(gang):
    pe = einhot(experten_politik(gang))
    assert B.rueckgabe(gang, pe, T) == pytest.approx(7.0, abs=1e-12)        # -1 -1 +9, danach nichts mehr
    assert B.rueckgabe(gang, pe, 3) == pytest.approx(7.0, abs=1e-12)        # das Ziel wird im dritten Schritt erreicht
    assert B.rueckgabe(gang, pe, 2) == pytest.approx(-2.0, abs=1e-12)       # nach zwei Schritten noch -1 -1


def test_lerner_mit_einem_fehler_hat_rueckgabe_minus_4_und_regret_11(gang):
    a = experten_politik(gang)
    pe = einhot(a)
    pl = pe.copy()
    pl[1] = einhot(np.array([WEST]))[0]                                     # auf Feld 1 nach Westen
    b = B.bewerte(gang, pl, a, pe, T)
    assert b.rueckgabe_lerner == pytest.approx(-4.0, abs=1e-12)             # 0 -> 1 -> 0 -> 1 -> 0, je -1
    assert b.regret == pytest.approx(11.0, abs=1e-12) and b.ausfall
    assert b.pfadtreffer == pytest.approx(2 / 3, abs=1e-12)                 # 2 von 3 Pfadfeldern
    assert b.pfadfehler == pytest.approx(1.0, abs=1e-12) and not b.pfad_fehlerfrei


def test_fehlerraten_des_gangs_von_hand(gang):
    a = experten_politik(gang)
    pe = einhot(a)
    pl = pe.copy()
    pl[1] = einhot(np.array([WEST]))[0]
    assert B.fehlerrate(gang, pl, a, T, pe) == pytest.approx(1 / 3, abs=1e-12)   # unter der Verteilung des Experten: 1 Fehler auf 3 Pfadfeldern
    assert B.fehlerrate(gang, pl, a, T, pl) == pytest.approx(0.5, abs=1e-12)     # unter der eigenen: Feld 1 in 2 von 4 Schritten
    assert B.fehler_je_schritt(gang, pl, a, T) == pytest.approx(0.5, abs=1e-12)


def test_u_des_gangs_ist_11(gang):
    """Rest-Ertrag des Experten V_k und Q_k von Hand: bei k = 2 auf Feld 2 (V = 9, Westen: -1 + V_1(1) = -2, Lücke 11), bei k = 3 auf Feld 1 (8 gegen -3, Lücke 11)."""
    assert B.u_experte(gang, einhot(experten_politik(gang)), T) == pytest.approx(11.0, abs=1e-12)


def test_rueckgabe_mit_rutschen_im_gang_von_hand(gang_rutschen):
    """p = 0,2: Osten gelingt mit 0,8, sonst bleibt der Roboter stehen (die Querrichtungen führen gegen die Wand). Von Hand mit T = 4:
    t=0: -1; t=1: -1; t=2: -0,36 + 0,64 · (0,8 · 9 - 0,2) = 4,12; t=3: -0,104 + 0,384 · 7 = 2,584; Summe 4,704."""
    pe = einhot(experten_politik(gang_rutschen))
    assert B.rueckgabe(gang_rutschen, pe, 4) == pytest.approx(4.704, abs=1e-12)


def test_tabelle_im_gang(gang):
    daten = [(0, OST), (1, OST), (2, OST)]
    p = lerne(gang, daten, "Tabelle")
    assert np.array_equal(p[:3], einhot(np.array([OST, OST, OST])))
    assert np.allclose(p[3], 0.25)                                          # nie gesehen: gleichverteilt


def test_tabelle_nimmt_die_haeufigste_aktion_und_bei_gleichstand_die_kleinste(gang):
    p = lerne(gang, [(0, SUED), (0, NORD), (1, OST), (1, OST), (1, WEST)], "Tabelle")
    assert np.argmax(p[0]) == NORD                                          # 1 : 1, kleinster Index
    assert np.argmax(p[1]) == OST                                           # 2 : 1


def test_nn_nimmt_den_naechsten_bekannten_zustand(gang):
    p = lerne(gang, [(0, OST), (2, WEST)], "1-NN")
    assert np.argmax(p[1]) == OST          # Feld 1 ist von 0 und 2 gleich weit entfernt: der kleinere Zustandsindex gewinnt
    assert np.argmax(p[3]) == WEST         # das Ziel (Feld 3) liegt am nächsten an Feld 2
    assert np.argmax(p[0]) == OST and np.argmax(p[2]) == WEST


def test_baum_im_gang_von_hand(gang):
    """Daten Osten bei Spalte 0 und 1, Westen bei Spalte 2: die Aufteilung `Spalte <= 1` trennt rein (gewichtete Gini-Unreinheit 0)."""
    X = gang.xy[[0, 1, 2]]
    y = np.array([OST, OST, WEST])
    baum = baum_anpassen(X, y, 1)
    assert baum[0] == "knoten" and baum[1] == 1 and baum[2] == 1.0
    assert baum_vorhersage(baum, gang.xy[3]) == WEST and baum_blaetter(baum) == 2
    p = lerne(gang, [(0, OST), (1, OST), (2, WEST)], "Baum", 1)
    assert [int(np.argmax(r)) for r in p] == [OST, OST, WEST, WEST]


def test_baum_tiefe_begrenzt_die_blaetter():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 6, size=(40, 2)).astype(float)
    y = rng.integers(0, 4, size=40)
    for tiefe in range(1, 6):
        assert baum_blaetter(baum_anpassen(X, y, tiefe)) <= 2 ** tiefe


def test_lerner_ohne_daten_waehlt_gleichverteilt(gang):
    for art in ("Tabelle", "1-NN", "Baum"):
        assert np.allclose(lerne(gang, [], art), 0.25)


def test_ziel_muss_erreichbar_sein():
    wand = np.zeros((3, 3), dtype=bool)
    wand[2, 1] = wand[1, 0] = wand[1, 1] = True       # Start (2, 0) ist abgeschnitten
    wand[1, 0] = wand[2, 1] = True
    assert erreichbar(wand, (2, 0), (0, 2)) == []
    with pytest.raises(ValueError):
        aus_waenden(wand, 0.0)
