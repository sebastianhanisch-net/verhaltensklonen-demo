"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Seeds; so prüft der Test die Grenzen (Regret über 5, genau 0) und jede genannte Zahl direkt."""

import numpy as np

import bewertung as B
import vkl_evaluation as ev


def _bew(regret, treffer=0.9, j_exp=-8.0):
    return B.Bewertung(j_exp, j_exp - regret, regret, treffer, 1.0 if treffer < 1 else 0.0)


def test_ausfall_beginnt_ueber_regret_5():
    assert ev.verdict_lerner("Baum, Tiefe 3", 1, 0, _bew(5.0), 0.9)[0] == "info"          # genau 5: noch kein Ausfall
    kind, text = ev.verdict_lerner("Baum, Tiefe 3", 1, 0, _bew(5.01), 0.9)
    assert kind == "warning" and "**Ausfall**" in text


def test_ausfalltext_nennt_lerner_laeufe_rutschen_beide_trefferquoten_regret_und_rueckgaben():
    kind, text = ev.verdict_lerner("Baum, Tiefe 3", 1, 0, _bew(72.0, 0.944), 0.944)
    assert kind == "warning"
    for teil in ("**Baum, Tiefe 3** nach einem Lauf des Experten, Rutschen 0 %", "Pfadtrefferquote 94,4 %", "Regret 72,00", "Der Experte erzielt -8,00, der Lerner -80,00",
                 "Auf den Demonstrationen selbst trifft er 94,4 %", "über 5)"):
        assert teil in text, teil


def test_mehrere_laeufe_stehen_im_plural():
    assert "nach 11 Läufen des Experten, Rutschen 10 %" in ev.verdict_lerner("Tabelle", 11, 10, _bew(2.0), 1.0)[1]


def test_kleiner_regret_ist_info_und_regret_null_ist_success():
    kind, text = ev.verdict_lerner("Tabelle", 1, 10, _bew(2.28, 0.97), 1.0)
    assert kind == "info" and "Regret 2,28" in text and "kein Ausfall" in text
    kind, text = ev.verdict_lerner("Tabelle", 1, 0, _bew(0.0, 1.0), 1.0)
    assert kind == "success" and "Regret 0,00" in text and "dieselbe Rückgabe wie der Experte (-8,00)" in text


def test_ohne_demonstrationen_keine_trefferzahl_im_text():
    assert "Demonstrationen selbst" not in ev.verdict_lerner("Tabelle", 1, 0, _bew(0.0, 1.0), float("nan"))[1]


def _zeile(seed, regret, fehlerfrei):
    return {"seed": seed, "treffer": 1.0 if fehlerfrei else 0.9, "regret": regret, "ausfall": regret > B.AUSFALL_SCHWELLE, "fehlerfrei": fehlerfrei}


def test_streuung_zaehlt_ausfaelle_getrennt_nach_fehlerfreiem_pfad():
    zeilen = [_zeile(1, 0.0, True), _zeile(2, 0.0, True), _zeile(3, 72.0, False), _zeile(4, 72.0, False), _zeile(5, 3.0, False), _zeile(6, 6.0, True)]
    assert ev.ausfaelle(zeilen) == 3
    assert ev.fehler_zaehlung(zeilen) == {"frei": 3, "frei_ausfaelle": 1, "mit": 3, "mit_ausfaelle": 2}
    kind, text = ev.verdict_streuung(zeilen, "Baum, Tiefe 3", 1, 0)
    assert "**3 von 6 fielen aus**" in text and "1 von 3 Ausfällen" in text and "2 von 3" in text and "6 feste Labyrinthe" in text and "1 Lauf," in text
    assert kind == "info"                                                                   # genau die Hälfte: höchstens die Hälfte ist „info“


def test_streuung_art_nach_anteil_der_ausfaelle():
    keine = [_zeile(i, 0.0, True) for i in range(4)]
    assert ev.verdict_streuung(keine, "Tabelle", 3, 0)[0] == "success" and "3 Läufe" in ev.verdict_streuung(keine, "Tabelle", 3, 0)[1]
    meiste = [_zeile(i, 72.0, False) for i in range(3)] + [_zeile(9, 0.0, True)]
    assert ev.verdict_streuung(meiste, "Baum, Tiefe 3", 1, 0)[0] == "warning"             # 3 von 4: mehr als die Hälfte


def test_laeufe_verdikt_nennt_erste_und_letzte_zahl():
    zeilen = [{"laeufe": 1, "median": 7.73, "ausfaelle": 38, "von": 40}, {"laeufe": 3, "median": 4.7, "ausfaelle": 16, "von": 40}, {"laeufe": 11, "median": 2.02, "ausfaelle": 1, "von": 40}]
    kind, text = ev.verdict_laeufe(zeilen, "Tabelle", 10)
    assert kind == "success"
    assert "bei 1 Lauf fielen 38 von 40 Labyrinthen aus (Median des Regrets 7,73)" in text and "bei 11 Läufen 1 von 40 (Median 2,02)" in text and "Rutschen 10 %" in text


def test_laeufe_verdikt_ohne_besserung_ist_nur_info():
    zeilen = [{"laeufe": 1, "median": 0.0, "ausfaelle": 0, "von": 40}, {"laeufe": 11, "median": 0.0, "ausfaelle": 0, "von": 40}]
    assert ev.verdict_laeufe(zeilen, "Tabelle", 0)[0] == "info"


def test_zahlenformat_mit_komma():
    assert ev.zahl(2.5) == "2,50" and ev.zahl(5.0, 0) == "5" and ev.prozent(0.9444) == "94,4 %" and ev.prozent(np.float64(1.0)) == "100,0 %"


def test_streuung_ohne_fehlerfreies_labyrinth_nennt_das_statt_null_von_null():
    zeilen = [_zeile(1, 9.0, False), _zeile(2, 2.0, False)]
    kind, text = ev.verdict_streuung(zeilen, "Tabelle", 1, 10)
    assert "0 von 0" not in text and "In keinem Labyrinth trifft der Lerner jeden Pfadzustand sicher richtig" in text and "1 von 2 Ausfällen" in text
