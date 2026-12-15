"""Literaturtest (ORACLE-PLAYBOOK §5.1): die Schranke von Ross, Gordon und Bagnell (2011) für Verhaltensklonen.

Quelle: S. Ross, G. Gordon, J. A. Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011,
arXiv:1011.0686, Abschnitt 2.2, **Theorem 2.2** (Nummer nach der arXiv-Fassung, die Druckfassung kann abweichen; eingesehen 2026-12-14): Hat die gelernte Politik
unter ihrer **eigenen** Zustandsverteilung den mittleren Fehler ε je Schritt (Verlust 0-1 gegen die Expertenaktion), und ist u so, dass eine einzige Abweichung vom Experten den
Rest-Ertrag (Q-Wert des Experten mit k Schritten Rest) um höchstens u senkt, so gilt J(π) ≤ J(π*) + u · T · ε (Kosten; hier als Rückgabe: Regret ≤ u · T · ε).

Der Test prüft die Ungleichung an 320 gemessenen Fällen: 40 feste Labyrinthe (10 x 10, Zufalls-Seeds 100000 bis 100039), 2 Rutsch-Stufen (0 und 10 %), 4 Lerner
(Tabelle, 1-NN, Baum der Tiefe 3 und 5), je ein Lauf des Experten. Das ist eine Messung an diesen Fällen, kein Beweis des Satzes; der Satz selbst wurde nicht nachgerechnet."""

import numpy as np
import pytest

import bewertung as B
import vkl_evaluation as ev
from lerner import lerne

LERNER = (0, 1, 4, 6)       # Tabelle, 1-NN, Baum Tiefe 3, Baum Tiefe 5 (Indizes aus vkl_constants.LERNER_NAMEN)


def faelle():
    for rutschen in (0, 10):
        for seed, inst in ev.feste_instanzen(10, 22, rutschen):
            for lerner in LERNER:
                yield rutschen, seed, inst, lerner


def test_schranke_von_ross_et_al_haelt_in_320_faellen():
    gezaehlt = 0
    u_je_inst = {}
    for rutschen, seed, inst, lerner in faelle():
        s = ev.Settings(lerner=lerner, laeufe=1)
        daten = ev.demonstrationen(inst, seed, 1)
        pol = lerne(inst.lab, daten, s.art, s.tiefe)
        regret = B.bewerte(inst.lab, pol, inst.aktion, inst.experte, inst.T).regret
        eps = B.fehler_je_schritt(inst.lab, pol, inst.aktion, inst.T)
        u = u_je_inst.setdefault((rutschen, seed), B.u_experte(inst.lab, inst.experte, inst.T))
        assert regret <= u * inst.T * eps + 1e-9, (rutschen, seed, lerner, regret, u, eps)
        gezaehlt += 1
    assert gezaehlt == 320


def test_u_ist_ohne_rutschen_in_allen_40_labyrinthen_gleich_11():
    """Gemessen (nicht aus der Quelle): ohne Rutschen ist u in allen 40 festen Labyrinthen genau 11, also u/T = 0,1375 bei T = 80, weit unter dem Worst Case u ≈ T der Schranke.
    Mit 10 % Rutschen liegt u/T zwischen 0,116 und 0,124. Derselbe Wert 11 ergibt sich am Gang aus vier Feldern von Hand (tests/test_algorithm.py)."""
    ohne = [B.u_experte(i.lab, i.experte, i.T) for _s, i in ev.feste_instanzen(10, 22, 0)]
    assert ohne == pytest.approx([11.0] * 40, abs=1e-9)
    mit = [B.u_experte(i.lab, i.experte, i.T) / i.T for _s, i in ev.feste_instanzen(10, 22, 10)]
    assert 0.116 < min(mit) and max(mit) < 0.124 + 1e-3
