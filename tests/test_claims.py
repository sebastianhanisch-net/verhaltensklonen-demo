"""Jede Zahl der README (Abschnitt „Befunde“) wird hier nachgerechnet, mit denselben Funktionen wie in der App (`vkl_evaluation`).

Messbasis: 40 feste Labyrinthe (10 x 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), ein Lauf des Experten, wenn nichts anderes steht. Zur Stabilität dienen zwei weitere
Mengen von je 40 Labyrinthen (Seeds 200000 bis 200039 und 300000 bis 300039); die README nennt die Zählungen aller drei. Zählungen sind exakt, Mediane mit der in der README
gedruckten Genauigkeit."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import bewertung as B
import vkl_constants as C
import vkl_evaluation as ev
from lerner import lerne

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
BASEN = (100000, 200000, 300000)
TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6


@lru_cache(maxsize=None)
def menge(basis: int, rutschen: int):
    return tuple((s, ev.baue_instanz(10, 22, s, rutschen)) for s in range(basis, basis + 40))


@lru_cache(maxsize=None)
def zeilen(basis: int, rutschen: int, lerner: int, laeufe: int = 1):
    return tuple(tuple(sorted(z.items())) for z in ev.streuung(list(menge(basis, rutschen)), lerner, laeufe))


def z(basis, rutschen, lerner, laeufe=1):
    return [dict(t) for t in zeilen(basis, rutschen, lerner, laeufe)]


def med(werte):
    return float(np.median(werte))


def test_die_festen_labyrinthe_sind_die_der_app():
    assert C.SWEEP_SEEDS == tuple(range(100000, 100040)) and len(menge(100000, 0)) == 40


def test_experte_rueckgabe_ohne_rutschen():
    """Weg des Experten: 18 Schritte in 37 Labyrinthen (Rückgabe -8 = 17 · (-1) + 9), 20 Schritte in 2 (-10), 22 in 1 (-12)."""
    rueckgaben = sorted(round(B.rueckgabe(i.lab, i.experte, i.T)) for _s, i in menge(100000, 0))
    assert rueckgaben.count(-8) == 37 and rueckgaben.count(-10) == 2 and rueckgaben.count(-12) == 1
    assert med(rueckgaben) == -8.0


@pytest.mark.parametrize("basis", BASEN)
@pytest.mark.parametrize("lerner", [TABELLE, NN])
def test_tabelle_und_1nn_fallen_ohne_rutschen_nie_aus(basis, lerner):
    rows = z(basis, 0, lerner)
    assert ev.ausfaelle(rows) == 0 and max(abs(r["regret"]) for r in rows) < 1e-9 and min(r["treffer"] for r in rows) == pytest.approx(1.0, abs=1e-12)


def test_baum_ohne_rutschen_ausfaelle_und_mediane():
    b3, b5 = z(100000, 0, BAUM3), z(100000, 0, BAUM5)
    assert ev.ausfaelle(b3) == 31 and ev.ausfaelle(b5) == 13
    assert med([r["treffer"] for r in b3]) == pytest.approx(0.894, abs=5e-4) and med([r["treffer"] for r in b5]) == pytest.approx(1.0, abs=1e-12)
    assert med([r["regret"] for r in b3]) == pytest.approx(72.0, abs=5e-3) and med([r["regret"] for r in b5]) == pytest.approx(0.0, abs=5e-3)


def test_baum_ohne_rutschen_stabilitaet_ueber_drei_mengen():
    assert [ev.ausfaelle(z(b, 0, BAUM3)) for b in BASEN] == [31, 22, 30]
    assert [ev.ausfaelle(z(b, 0, BAUM5)) for b in BASEN] == [13, 8, 9]


def test_ohne_fehler_auf_dem_pfad_gibt_es_keinen_ausfall_mit_fehler_fast_immer():
    """p = 0, Hauptmenge: Baum 3: ohne Pfadfehler 0 von 8 Ausfällen, mit 31 von 32; Baum 5: 0 von 26 und 13 von 14."""
    assert ev.fehler_zaehlung(z(100000, 0, BAUM3)) == {"frei": 8, "frei_ausfaelle": 0, "mit": 32, "mit_ausfaelle": 31}
    assert ev.fehler_zaehlung(z(100000, 0, BAUM5)) == {"frei": 26, "frei_ausfaelle": 0, "mit": 14, "mit_ausfaelle": 13}
    for basis in BASEN:                                           # in allen drei Mengen und beiden Bäumen: ohne Pfadfehler nie ein Ausfall
        for lerner in (BAUM3, BAUM5):
            assert ev.fehler_zaehlung(z(basis, 0, lerner))["frei_ausfaelle"] == 0


def test_mit_rutschen_ein_lauf_ausfaelle():
    erwartet = {TABELLE: [38, 38, 35], NN: [34, 34, 34], BAUM3: [39, 36, 36], BAUM5: [27, 24, 20]}
    for lerner, zahlen in erwartet.items():
        assert [ev.ausfaelle(z(b, 10, lerner)) for b in BASEN] == zahlen, C.LERNER_NAMEN[lerner]


def test_mit_rutschen_tabelle_ein_lauf_mediane_und_demonstrationen():
    rows = z(100000, 10, TABELLE)
    assert med([r["treffer"] for r in rows]) == pytest.approx(0.910, abs=5e-4) and med([r["regret"] for r in rows]) == pytest.approx(7.73, abs=5e-3)
    assert not any(r["fehlerfrei"] for r in rows)                  # mit Rutschen ist der Pfad in keinem der 40 Labyrinthe fehlerfrei getroffen
    # auf den Demonstrationen selbst trifft die Tabelle zu 100 % (gleichzeitig 38 von 40 Ausfälle)
    for seed, inst in menge(100000, 10):
        daten = ev.demonstrationen(inst, seed, 1)
        pol = lerne(inst.lab, daten, "Tabelle")
        assert np.mean([pol[s, a] for s, a in daten]) == 1.0


def test_mehr_laeufe_tabelle_mit_rutschen():
    reihe = ev.sweep_laeufe(list(menge(100000, 10)), TABELLE)
    assert [r["laeufe"] for r in reihe] == [1, 2, 3, 5, 8, 11]
    assert [r["ausfaelle"] for r in reihe] == [38, 23, 16, 9, 3, 1]
    assert [round(r["median"], 2) for r in reihe] == pytest.approx([7.73, 5.73, 4.73, 3.75, 2.79, 2.02], abs=5e-3)


def test_mehr_laeufe_stabilitaet_tabelle():
    for basis, erwartet in ((200000, [38, 27, 18, 11, 6, 0]), (300000, [35, 23, 18, 10, 1, 0])):
        assert [r["ausfaelle"] for r in ev.sweep_laeufe(list(menge(basis, 10)), TABELLE)] == erwartet


def test_mehr_laeufe_helfen_dem_flachen_baum_nicht():
    """Baum Tiefe 3, 10 % Rutschen: 39 Ausfälle bei einem Lauf, 40 bei elf (Hauptmenge); 36 -> 34 und 36 -> 36 in den beiden anderen Mengen."""
    erwartet = {100000: (39, 40), 200000: (36, 34), 300000: (36, 36)}
    for basis, (erste, letzte) in erwartet.items():
        reihe = ev.sweep_laeufe(list(menge(basis, 10)), BAUM3, (1, 11))
        assert (reihe[0]["ausfaelle"], reihe[1]["ausfaelle"]) == (erste, letzte), basis


def test_baum_tiefe_5_mit_rutschen_zaehlungen_ueber_laeufe():
    """Tiefe 5 mit 10 % Rutschen: 27, 25, 27, 23, 25, 24 Ausfälle bei 1, 2, 3, 5, 8, 11 Läufen (Hauptmenge): keine einheitliche Besserung."""
    reihe = ev.sweep_laeufe(list(menge(100000, 10)), BAUM5)
    assert [r["ausfaelle"] for r in reihe] == [27, 25, 27, 23, 25, 24]
    assert [round(r["median"], 2) for r in reihe][0] == pytest.approx(19.64, abs=5e-3) and round(reihe[-1]["median"], 2) == pytest.approx(9.20, abs=5e-3)


def test_ausfallzaehlung_haengt_mit_rutschen_an_der_schwelle_und_ohne_nicht():
    """README, Grenzen: Tabelle, 10 % Rutschen, ein Lauf: 38 von 40 bei Schwelle 5, 14 bei Schwelle 10; ohne Rutschen bleiben Baum Tiefe 3 (31) und 5 (13) für Schwellen 1 bis 60 gleich."""
    rows = z(100000, 10, TABELLE)
    assert [sum(1 for r in rows if r["regret"] > s) for s in (5, 10)] == [38, 14]
    for lerner, erwartet in ((BAUM3, 31), (BAUM5, 13)):
        rows = z(100000, 0, lerner)
        assert [sum(1 for r in rows if r["regret"] > s) for s in (1, 2, 5, 10, 20, 40, 60)] == [erwartet] * 7, lerner


def test_readme_nennt_die_gemessenen_zahlen():
    for text in ("31 von 40", "13 von 40", "22 und 30", "8 und 9", "38 von 40", "34 von 40", "39 von 40", "27 von 40", "0 von 8", "31 von 32", "0 von 26", "13 von 14",
                 "38, 23, 16, 9, 3 und 1", "7,73", "2,02", "*u* = 11", "320"):
        assert text in README, text


def test_standardfall_ein_einziger_pfadfehler_genuegt_fuer_den_ausfall():
    """Standardfall der App (Baum Tiefe 3, ein Lauf, ohne Rutschen, Seed 1): genau ein falscher Pfadschritt, Regret 72,00, Rückgabe -80 statt -8."""
    a = ev.analysiere(ev.Settings())
    assert a.bew.pfadfehler == pytest.approx(1.0, abs=1e-9) and a.bew.regret == pytest.approx(72.0, abs=5e-3)
    assert a.bew.rueckgabe_lerner == pytest.approx(-80.0, abs=5e-3) and a.bew.rueckgabe_experte == pytest.approx(-8.0, abs=5e-3)
    assert not a.spur_ziel
