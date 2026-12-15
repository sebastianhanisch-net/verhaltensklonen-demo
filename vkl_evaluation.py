"""Kennzahlen, Verdikt-Logik und Messreihen der Demo „Verhaltensklonen“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass
from statistics import median

import numpy as np

import bewertung as B
import vkl_constants as C
from experte import einhot, experten_politik
from labyrinth import Labyrinth, lauf, neues_labyrinth
from lerner import lerne
from vkl_rng import SplitMix64


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    laeufe: int = C.DEFAULT_LAEUFE
    lerner: int = C.DEFAULT_LERNER

    @property
    def art(self) -> str:
        return "Tabelle" if self.lerner == 0 else "1-NN" if self.lerner == 1 else "Baum"

    @property
    def tiefe(self) -> int:
        return self.lerner - 1 if self.lerner >= 2 else 0

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]


@dataclass(frozen=True)
class Instanz:
    """Labyrinth mit seinem Experten: ändert sich nur mit Größe, Regalanteil, Seed und Rutschen, nicht mit Lerner und Läufen."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray       # a*(s)
    experte: np.ndarray      # einhot-Politik des Experten


def baue_instanz(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    aktion = experten_politik(lab)
    return Instanz(lab, B.horizont(groesse, groesse), aktion, einhot(aktion))


def demonstrationen(inst: Instanz, seed: int, laeufe: int) -> list:
    """Paare (Zustand, Aktion) aus `laeufe` Läufen des Experten; Zufalls-Seed = Labyrinth-Seed + Versatz."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    daten = []
    for _ in range(laeufe):
        daten += lauf(inst.lab, inst.experte, inst.T, rng)
    return daten


def experten_pfad(inst: Instanz) -> list:
    """Zustände des Experten, wenn er nie rutscht (jeweils der wahrscheinlichste Nachfolger), bis zum Ziel oder höchstens T Schritte."""
    s, pfad = inst.lab.start, []
    for _ in range(inst.T):
        pfad.append(s)
        if s == inst.lab.ziel:
            break
        s = int(np.argmax(inst.lab.P[s, int(inst.aktion[s])]))
    return pfad


@dataclass(frozen=True)
class Analyse:
    inst: Instanz
    daten: list
    politik: np.ndarray
    bew: B.Bewertung
    demo_treffer: float       # Trefferquote auf den Demonstrationen selbst (Anteil der gelernten Wahrscheinlichkeit auf der Demo-Aktion)
    pfad: list
    spur: list                # ein Lauf des Lerners: Zustände in Besuchsreihenfolge, mit Start
    spur_ziel: bool
    spur_rueckgabe: float


def spur_des_lerners(inst: Instanz, politik: np.ndarray, seed: int):
    """Ein Lauf des Lerners (Zufalls-Seed + doppelter Versatz): Zustände in Besuchsreihenfolge mit dem Start, ob das Ziel erreicht wurde, und die Rückgabe des Laufs."""
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    lab = inst.lab
    s, zustaende, rueck = lab.start, [lab.start], 0.0
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        a = rng.choice(politik[s])
        t = rng.choice(lab.P[s, a])
        rueck += 9.0 if t == lab.ziel else -1.0
        zustaende.append(t)
        s = t
    return zustaende, s == lab.ziel, rueck


def analysiere(settings: Settings) -> Analyse:
    inst = baue_instanz(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    daten = demonstrationen(inst, settings.seed, settings.laeufe)
    politik = lerne(inst.lab, daten, settings.art, settings.tiefe)
    bew = B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T)
    demo_treffer = float(np.mean([politik[s, a] for s, a in daten])) if daten else float("nan")
    spur, im_ziel, rueck = spur_des_lerners(inst, politik, settings.seed)
    return Analyse(inst, daten, politik, bew, demo_treffer, experten_pfad(inst), spur, im_ziel, rueck)


# --- Messreihen über feste Labyrinthe --------------------------------------------------------------------------------------------------------

def feste_instanzen(groesse: int, regal: int, rutschen: int) -> list:
    return [(seed, baue_instanz(groesse, regal, seed, rutschen)) for seed in C.SWEEP_SEEDS]


def streuung(instanzen: list, lerner: int, laeufe: int) -> list:
    """Je festem Labyrinth: Pfadtrefferquote und Regret des Lerners nach `laeufe` Läufen des Experten. Zeilen {seed, treffer, regret, ausfall}."""
    s = Settings(lerner=lerner, laeufe=laeufe)
    zeilen = []
    for seed, inst in instanzen:
        daten = demonstrationen(inst, seed, laeufe)
        politik = lerne(inst.lab, daten, s.art, s.tiefe)
        b = B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T)
        zeilen.append({"seed": seed, "treffer": b.pfadtreffer, "regret": b.regret, "ausfall": b.ausfall, "fehlerfrei": b.pfad_fehlerfrei})
    return zeilen


def ausfaelle(zeilen: list) -> int:
    return sum(1 for z in zeilen if z["ausfall"])


def sweep_laeufe(instanzen: list, lerner: int, laeufe_liste=C.LAEUFE_SWEEP) -> list:
    """Median des Regrets und Zahl der Ausfälle über die festen Labyrinthe, je Zahl der Experten-Läufe."""
    zeilen = []
    for n in laeufe_liste:
        z = streuung(instanzen, lerner, n)
        regrets = [r["regret"] for r in z]
        zeilen.append({"laeufe": n, "median": median(regrets), "ausfaelle": ausfaelle(z), "von": len(z), "low": min(regrets), "high": max(regrets)})
    return zeilen


def fehler_zaehlung(zeilen: list) -> dict:
    """Zählung für das Experiment „Wann fällt ein Lerner aus?“: Ausfälle in den Labyrinthen, in denen der Lerner den Expertenpfad fehlerfrei trifft, und in den übrigen."""
    frei = [z for z in zeilen if z["fehlerfrei"]]
    mit = [z for z in zeilen if not z["fehlerfrei"]]
    return {"frei": len(frei), "frei_ausfaelle": ausfaelle(frei), "mit": len(mit), "mit_ausfaelle": ausfaelle(mit)}


# --- Verdikte (reine Funktionen) ---------------------------------------------------------------------------------------------------------------

def prozent(x: float) -> str:
    return f"{100.0 * x:.1f}".replace(".", ",") + " %"


def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def verdict_lerner(name: str, laeufe: int, rutschen: int, bew: B.Bewertung, demo_treffer: float) -> tuple:
    """Verdikt der Kernfrage für EIN Labyrinth: (Art, Text). Nennt Lerner, Läufe, Rutschen, beide Trefferquoten und den Regret."""
    lauf_text = "einem Lauf" if laeufe == 1 else f"{laeufe} Läufen"
    kopf = f"**{name}** nach {lauf_text} des Experten, Rutschen {rutschen} %: "
    demo = "" if np.isnan(demo_treffer) else f" Auf den Demonstrationen selbst trifft er {prozent(demo_treffer)}."
    if bew.regret > B.AUSFALL_SCHWELLE:
        return "warning", (kopf + f"Pfadtrefferquote {prozent(bew.pfadtreffer)}, Regret {zahl(bew.regret)}: **Ausfall** (Regret über {zahl(B.AUSFALL_SCHWELLE, 0)}). "
                           f"Der Experte erzielt {zahl(bew.rueckgabe_experte)}, der Lerner {zahl(bew.rueckgabe_lerner)}." + demo)
    if bew.regret > 1e-9:
        return "info", (kopf + f"Pfadtrefferquote {prozent(bew.pfadtreffer)}, Regret {zahl(bew.regret)} (Experte {zahl(bew.rueckgabe_experte)}, Lerner "
                        f"{zahl(bew.rueckgabe_lerner)}): kein Ausfall, aber nicht ganz so gut wie der Experte." + demo)
    return "success", (kopf + f"Pfadtrefferquote {prozent(bew.pfadtreffer)}, Regret {zahl(max(bew.regret, 0.0))}: der Lerner erzielt dieselbe Rückgabe wie der Experte "
                       f"({zahl(bew.rueckgabe_experte)})." + demo)


def verdict_streuung(zeilen: list, name: str, laeufe: int, rutschen: int) -> tuple:
    """Verdikt des Experiments über die festen Labyrinthe: Zählung der Ausfälle, getrennt nach Pfadtrefferquote ab und unter der Schwelle."""
    n = len(zeilen)
    z = fehler_zaehlung(zeilen)
    kopf = (f"**{name}**, {laeufe} {'Lauf' if laeufe == 1 else 'Läufe'}, Rutschen {rutschen} %, {n} feste Labyrinthe: **{ausfaelle(zeilen)} von {n} fielen aus** "
            f"(Regret über {zahl(B.AUSFALL_SCHWELLE, 0)}). ")
    if z["frei"] == 0:
        text = kopf + f"In keinem Labyrinth trifft der Lerner jeden Pfadzustand sicher richtig (mindestens einer falsch oder mit Wahrscheinlichkeit unter 1): {z['mit_ausfaelle']} von {z['mit']} Ausfällen."
    else:
        text = (kopf + f"Wo der Lerner den Expertenpfad ohne jeden Fehler trifft: {z['frei_ausfaelle']} von {z['frei']} Ausfällen; "
                f"wo er mindestens einen Pfadzustand falsch (oder mit Wahrscheinlichkeit unter 1) wählt: {z['mit_ausfaelle']} von {z['mit']}.")
    return ("success" if ausfaelle(zeilen) == 0 else "info" if ausfaelle(zeilen) * 2 <= n else "warning"), text


def verdict_laeufe(zeilen: list, name: str, rutschen: int) -> tuple:
    """Verdikt des Experiments „mehr Demonstrationen“: erste und letzte Zahl der Läufe mit Ausfällen und Median des Regrets."""
    erste, letzte = zeilen[0], zeilen[-1]
    text = (f"**{name}**, Rutschen {rutschen} %: bei {erste['laeufe']} {'Lauf' if erste['laeufe'] == 1 else 'Läufen'} fielen {erste['ausfaelle']} von {erste['von']} "
            f"Labyrinthen aus (Median des Regrets {zahl(erste['median'])}), bei {letzte['laeufe']} Läufen {letzte['ausfaelle']} von {letzte['von']} "
            f"(Median {zahl(letzte['median'])}).")
    if letzte["ausfaelle"] < erste["ausfaelle"]:
        return "success", text
    return "info", text
