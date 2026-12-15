"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2, metamorph): Beziehungen, die gelten müssen, ohne dass man das richtige Ergebnis kennt.

Jede Eigenschaft ist eine belegte Aussage über das Verfahren (Voraussetzung im Docstring), geprüft an festen Zufalls-Seeds."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import bewertung as B
import vkl_evaluation as ev
from experte import einhot, experten_politik
from labyrinth import neues_labyrinth
from lerner import lerne

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(200, 220)


@pytest.mark.parametrize("seed", SEEDS)
def test_ohne_rutschen_aendern_weitere_laeufe_die_datenmenge_nicht(seed):
    """Voraussetzung p = 0: Der Experte ist deterministisch, jeder Lauf ist derselbe Weg."""
    inst = ev.baue_instanz(10, 22, seed, 0)
    eins = ev.demonstrationen(inst, seed, 1)
    fuenf = ev.demonstrationen(inst, seed, 5)
    assert set(fuenf) == set(eins) and len(fuenf) == 5 * len(eins)


@pytest.mark.parametrize("seed", SEEDS)
def test_tabelle_und_1nn_treffen_die_demonstrationen_immer_zu_100_prozent(seed):
    """Der Experte wählt auf jedem Feld immer dieselbe Richtung (auch mit Rutschen); die Mehrheit je Feld ist darum seine Richtung."""
    for rutschen in (0, 10):
        inst = ev.baue_instanz(10, 22, seed, rutschen)
        daten = ev.demonstrationen(inst, seed, 3)
        for art in ("Tabelle", "1-NN"):
            pol = lerne(inst.lab, daten, art)
            assert np.mean([pol[s, a] for s, a in daten]) == 1.0


@pytest.mark.parametrize("seed", SEEDS)
def test_tabelle_mit_allen_feldern_hat_regret_null(seed):
    inst = ev.baue_instanz(8, 22, seed, 10)
    daten = [(s, int(inst.aktion[s])) for s in range(inst.lab.n_zustaende) if s != inst.lab.ziel]
    pol = lerne(inst.lab, daten, "Tabelle")
    assert B.bewerte(inst.lab, pol, inst.aktion, inst.experte, inst.T).regret == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_der_experte_hat_gegen_sich_selbst_regret_null_und_trifft_alles(seed):
    inst = ev.baue_instanz(10, 22, seed, 10)
    b = B.bewerte(inst.lab, inst.experte, inst.aktion, inst.experte, inst.T)
    assert b.regret == 0.0 and b.pfadtreffer == pytest.approx(1.0, abs=1e-12) and b.pfad_fehlerfrei


@pytest.mark.parametrize("seed", SEEDS)
def test_reihenfolge_der_demonstrationen_aendert_keinen_lerner(seed):
    inst = ev.baue_instanz(10, 22, seed, 10)
    daten = ev.demonstrationen(inst, seed, 3)
    gemischt = list(reversed(daten))
    for art, tiefe in (("Tabelle", 0), ("1-NN", 0), ("Baum", 3), ("Baum", 5)):
        assert np.array_equal(lerne(inst.lab, daten, art, tiefe), lerne(inst.lab, gemischt, art, tiefe))


@pytest.mark.parametrize("seed", SEEDS)
def test_verdoppelte_daten_aendern_tabelle_1nn_und_baum_nicht(seed):
    """Alle Paare doppelt: Mehrheiten, Abstände und Gini-Anteile bleiben gleich (die Gleichstandsregeln hängen nur an Reihenfolge der Schwellen, nicht an der Zahl)."""
    inst = ev.baue_instanz(10, 22, seed, 10)
    daten = ev.demonstrationen(inst, seed, 2)
    for art, tiefe in (("Tabelle", 0), ("1-NN", 0), ("Baum", 4)):
        assert np.array_equal(lerne(inst.lab, daten, art, tiefe), lerne(inst.lab, daten + daten, art, tiefe))


@pytest.mark.parametrize("seed", range(10))
def test_positive_skalierung_der_belohnung_aendert_den_experten_nicht_und_skaliert_den_regret(seed):
    """Value Iteration ist gegen Multiplikation aller Belohnungen mit c > 0 unveränderlich (hier c = 2)."""
    lab = neues_labyrinth(8, 8, seed, 0.22, 0.1)
    lab2 = dataclasses.replace(lab, R=2.0 * lab.R)
    assert np.array_equal(experten_politik(lab), experten_politik(lab2))
    a = experten_politik(lab)
    pe = einhot(a)
    T = B.horizont(8, 8)
    pl = lerne(lab, [(s, int(a[s])) for s in range(0, lab.n_zustaende, 3)], "Tabelle")
    assert B.bewerte(lab2, pl, a, pe, T).regret == pytest.approx(2.0 * B.bewerte(lab, pl, a, pe, T).regret, abs=1e-9)


def test_regret_ist_in_den_gemessenen_faellen_nie_negativ():
    """Der Experte rechnet mit gamma = 0,99 und ist für genau T Schritte nicht exakt optimal; ein Regret knapp unter 0 wäre möglich. Gemessen: in 18 Fällen je Labyrinth (6 Lerner,
    1, 3 und 11 Läufe) und den ersten 10 festen Labyrinthen mit Rutschen 0, 10 und 20 % (540 Fälle) nie unter -1e-9 (die Messung über alle 40 Labyrinthe, ebenfalls ohne Fall unter -1e-9, steht im Scratch-Lauf)."""
    kleinster = 0.0
    for rutschen in (0, 10, 20):
        for seed, inst in ev.feste_instanzen(10, 22, rutschen)[:10]:
            for lerner in (0, 1, 2, 4, 6, 9):
                for laeufe in (1, 3, 11):
                    s = ev.Settings(lerner=lerner, laeufe=laeufe)
                    pol = lerne(inst.lab, ev.demonstrationen(inst, seed, laeufe), s.art, s.tiefe)
                    kleinster = min(kleinster, B.bewerte(inst.lab, pol, inst.aktion, inst.experte, inst.T).regret)
    assert kleinster >= -1e-9


def test_gleicher_seed_gleiche_ausgabe_auch_in_einem_zweiten_prozess():
    """`set`- und `dict`-Reihenfolgen hängen von PYTHONHASHSEED ab; dasselbe Szenario muss in zwei Prozessen mit anderem Hash-Seed dieselben Zahlen liefern."""
    code = (
        "import sys; sys.path.insert(0, %r); import vkl_evaluation as ev; "
        "a = ev.analysiere(ev.Settings(seed=3, rutschen=10, lerner=4, laeufe=2)); "
        "print(repr((a.bew.regret, a.bew.pfadtreffer, a.demo_treffer, a.spur, a.pfad, len(a.daten))))" % str(ROOT)
    )
    ausgaben = []
    for hashseed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        ausgaben.append(r.stdout.strip())
    assert ausgaben[0] == ausgaben[1] and ausgaben[0]


@pytest.mark.parametrize("seed", SEEDS)
def test_ohne_rutschen_ist_die_trefferquote_auf_den_demonstrationen_die_pfadtrefferquote(seed):
    """Voraussetzung p = 0: Die Paare sind genau die Felder des Expertenpfads, bei n Läufen n-mal; beide Zahlen gewichten dieselben Felder gleich (bei 1 und 5 Läufen geprüft)."""
    for lerner in (0, 1, 2, 4, 6, 9):
        for laeufe in (1, 5):
            a = ev.analysiere(ev.Settings(seed=seed, lerner=lerner, laeufe=laeufe, rutschen=0))
            assert a.demo_treffer == pytest.approx(a.bew.pfadtreffer, abs=1e-12), (lerner, laeufe)
