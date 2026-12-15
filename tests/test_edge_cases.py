"""Randfälle: kleinstes und größtes Raster, Regalanteil am Rand, nur ein Feld, keine Daten, höchste Rutschwahrscheinlichkeit."""

import numpy as np
import pytest

import bewertung as B
import vkl_constants as C
import vkl_evaluation as ev
from labyrinth import aus_waenden, neues_labyrinth, ziehe_wand
from lerner import lerne


def test_kleinstes_und_groesstes_raster_laufen_durch():
    for groesse in (C.GROESSE_MIN, C.GROESSE_MAX):
        a = ev.analysiere(ev.Settings(groesse=groesse, seed=C.SEED_MAX, rutschen=C.RUTSCHEN_MAX, laeufe=C.LAEUFE_MAX, lerner=C.LERNER_MAX))
        assert a.bew.pfadtreffer <= 1.0 + 1e-12 and a.bew.rueckgabe_experte > -B.horizont(groesse, groesse)


def test_regalanteil_am_rand_liefert_ein_erreichbares_labyrinth():
    for regal in (C.REGAL_MIN, C.REGAL_MAX):
        for seed in range(10):
            lab = neues_labyrinth(C.GROESSE_MAX, C.GROESSE_MAX, seed, regal / 100, 0.0)
            assert lab.ziel != lab.start and lab.n_zustaende >= 2 * (C.GROESSE_MAX - 1) + 1     # mindestens ein Weg von der Länge des kürzesten Wegs


def test_start_und_ziel_sind_nie_regale():
    for seed in range(30):
        wand = ziehe_wand(6, 6, seed, 0.35)
        assert not wand[5, 0] and not wand[0, 5]


def test_start_gleich_ziel_ein_feld_ist_regret_null():
    """1 x 1: Start und Ziel sind dasselbe Feld; der Experte tut nichts, und jede Politik hat Rückgabe 0."""
    lab = aus_waenden(np.zeros((1, 1), dtype=bool), 0.0, start=(0, 0), ziel=(0, 0))
    assert lab.n_zustaende == 1 and lab.start == lab.ziel
    pol = lerne(lab, [], "Tabelle")
    assert B.rueckgabe(lab, pol, 4) == 0.0


def test_ohne_daten_waehlt_jeder_lerner_gleichverteilt_und_hat_keine_nan():
    inst = ev.baue_instanz(6, 22, 3, 0)
    for lerner in range(C.LERNER_MIN, C.LERNER_MAX + 1):
        s = ev.Settings(lerner=lerner)
        pol = lerne(inst.lab, [], s.art, s.tiefe)
        b = B.bewerte(inst.lab, pol, inst.aktion, inst.experte, inst.T)
        assert np.allclose(pol, 0.25) and not np.isnan(b.regret) and not np.isnan(b.pfadtreffer)


def test_trefferquote_auf_leeren_demonstrationen_wird_nicht_als_zahl_ausgegeben():
    """Mit weniger als einem Lauf (Experte steht schon im Ziel) wäre die Mitteilung leer: die App zeigt dann einen Strich statt nan."""
    lab = aus_waenden(np.zeros((1, 1), dtype=bool), 0.0, start=(0, 0), ziel=(0, 0))
    inst = ev.Instanz(lab, 4, np.array([0]), np.array([[1.0, 0, 0, 0]]))
    assert ev.demonstrationen(inst, 1, 2) == []


@pytest.mark.parametrize("lerner", [0, 1, 9])
def test_hoechste_rutschwahrscheinlichkeit_ist_gueltig(lerner):
    a = ev.analysiere(ev.Settings(rutschen=C.RUTSCHEN_MAX, lerner=lerner, laeufe=1))
    assert np.allclose(a.inst.lab.P.sum(axis=2), 1.0) and np.isfinite(a.bew.regret)
