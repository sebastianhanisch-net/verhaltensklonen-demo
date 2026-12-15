"""Verhaltensklonen: Nachahmen aus Beispielen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Lagerroboter im Labyrinth aus Regalen. Der Experte (Value Iteration) kennt den kürzesten Weg und zeigt Paare (Feld, Richtung); ein Lerner
macht daraus eine Regel. Gemessen werden Pfadtrefferquote und Regret, exakt aus fortgeschriebenen Zustandsverteilungen.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bewertung as B
import vkl_constants as C
import vkl_evaluation as ev
from labyrinth import AKTION_NAMEN
from vkl_layout import dunkles_design, kopf_css
from vkl_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from vkl_visualization import build_karte, build_laeufe, build_streuung

st.set_page_config(page_title="Verhaltensklonen – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=16)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_resource(show_spinner=False, max_entries=6)
def _instanzen(groesse, regal, rutschen):
    return ev.feste_instanzen(groesse, regal, rutschen)


@st.cache_data(show_spinner=False)
def _streuung(groesse, regal, rutschen, lerner, laeufe):
    return ev.streuung(_instanzen(groesse, regal, rutschen), lerner, laeufe)


@st.cache_data(show_spinner=False)
def _sweep_laeufe(groesse, regal, rutschen, lerner):
    return ev.sweep_laeufe(_instanzen(groesse, regal, rutschen), lerner)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in vkl_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚶 Verhaltensklonen: Nachahmen aus Beispielen")
st.markdown(
    """
**Verhaltensklonen** bringt einem Roboter bei, einen **Experten** nachzuahmen: Er sieht nur, **welche Richtung der Experte auf welchem Feld gewählt hat**, und lernt daraus
eine Regel „Feld → Richtung“, ganz ohne Belohnung. Hier ist der Experte ein **Lagerroboter im Labyrinth** aus Regalen, der den kürzesten Weg zur Packstation kennt.
Die Kernfrage: **Wie gut ist die gelernte Regel, und woran erkennt man das?** Das Maß ist der **Regret**, also das, was die Regel gegenüber dem Experten an Rückgabe verschenkt;
die **Pfadtrefferquote** zeigt, in wie viel Prozent der Schritte des Experten sie ihm folgt (erwartet, auch mit Rutschen). Dies ist das erste Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning).

Weiter unten: zwei **🔬 Experimente** über 40 feste Labyrinthe, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Verhaltensklonen", expanded=True):
    st.markdown(
        """
1. **Der Experte läuft** und zeigt Paare **(Feld, Richtung)**. Er kennt das Labyrinth und wählt auf jedem Feld die Richtung des kürzesten Wegs.
2. **Ein Lerner macht daraus eine Regel** „Feld → Richtung“, wie bei gewöhnlichem überwachtem Lernen: eine **Tabelle** (merkt sich die gezeigte Richtung je Feld),
   **1-NN** (nimmt auf einem unbekannten Feld die Richtung des nächsten bekannten) oder ein **flacher Baum** (teilt das Raster nach Zeile und Spalte).
3. **Die Regel läuft allein.** Gemessen wird nicht, wie gut sie die Beispiele trifft, sondern wie viel Rückgabe sie gegenüber dem Experten verschenkt (**Regret**).

*Abgrenzung:* Der Lerner sieht keine Belohnung; das unterscheidet das Verfahren vom Reinforcement Learning. Auch eine Regel aus Logdaten bewerten (Off-Policy-Auswertung) ist etwas anderes.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des Rasters", *bounds("groesse_slider"), key="groesse_slider", help="Das Labyrinth ist quadratisch; der Start liegt unten links, die Packstation oben rechts.")
    regal = st.slider("Regale in % der Felder", *bounds("regal_slider"), key="regal_slider", help="Wahrscheinlichkeit, mit der ein Feld ein Regal ist (der tatsächliche Anteil schwankt je Labyrinth). Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider", help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen (je die Hälfte).")
    seed = st.number_input("Zufalls-Seed des Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🎓 Lerner")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Tabelle: merkt sich die gezeigte Richtung je Feld. 1-NN: Richtung des nächsten bekannten Felds. Baum: Entscheidungsbaum der gewählten Tiefe auf Zeile und Spalte.")
    laeufe = st.slider("Läufe des Experten (Daten)", *bounds("laeufe_slider"), key="laeufe_slider", help="Aus wie vielen Läufen des Experten der Lerner lernt. Ohne Rutschen ist jeder Lauf derselbe Weg.")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen),
                   "laeufe_slider": int(laeufe), "lerner_select": int(lerner)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(laeufe), int(lerner))
a = _analyse(settings)
lab = a.inst.lab
S = lab.n_zustaende

# --- 1. Labyrinth und Experte ---------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Labyrinth und Experte")
st.plotly_chart(build_karte(lab, a.pfad, a.inst.aktion), width="stretch", key="karte_experte")
st.caption(
    f"Die Pfeile zeigen, welche Richtung der Experte auf jedem erreichbaren Feld wählt; das gelbe Band ist sein Weg ohne Rutschen ({len(a.pfad) - 1} Schritte). "
    f"Braun: Regale; grau: freie Felder, die der Roboter nie erreichen kann. Der Experte erzielt erwartet {ev.zahl(a.bew.rueckgabe_experte)} "
    f"(−1 je Schritt, +9 beim Betreten der Packstation, höchstens {a.inst.T} Schritte)."
)

# --- 2. Demonstrationen ---------------------------------------------------------------------------------------------------------------------

st.markdown("## 2️⃣ Die Demonstrationen")
st.markdown(
    f"Der Experte läuft **{settings.laeufe} Mal** und liefert **{len(a.daten)} Paare** (Feld, Richtung); "
    f"das sind **{len(set(s for s, _a in a.daten))} verschiedene Felder** von {S} erreichbaren."
)
zeilen = [{"Nr.": i + 1, "Feld (Zeile, Spalte)": f"({lab.zellen[s][0] + 1}, {lab.zellen[s][1] + 1})", "Richtung": AKTION_NAMEN[int(act)]} for i, (s, act) in enumerate(a.daten[:60])]
st.dataframe(zeilen, hide_index=True, width="stretch", height=min(35 * (len(zeilen) + 1) + 3, 280))
if len(a.daten) > 60:
    st.caption(f"Die ersten 60 von {len(a.daten)} Paaren.")

# --- 3. Der Lerner --------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 3️⃣ Der Lerner: {settings.lerner_name}")
politik = a.politik
unbekannt = np.all(np.isclose(politik, 0.25), axis=1)
unbekannt[lab.ziel] = False
gewaehlt = politik.argmax(axis=1)
richtig = gewaehlt == a.inst.aktion
farben = [C.COLOR_UNBEKANNT if unbekannt[s] else (C.COLOR_RICHTIG if richtig[s] else C.COLOR_FALSCH) for s in range(S)]
st.plotly_chart(build_karte(lab, a.pfad, gewaehlt, pfeil_farben=farben, unbekannt=unbekannt, spur=a.spur), width="stretch", key="karte_lerner")
auf_pfad = [s for s in a.pfad if s != lab.ziel]
falsch_auf_pfad = [s for s in auf_pfad if not richtig[s] or unbekannt[s]]
if a.spur_ziel:
    spur_text = f"Der orange Lauf erreicht die Packstation nach {len(a.spur) - 1} Schritten (Rückgabe dieses Laufs {ev.zahl(a.spur_rueckgabe)})."
else:
    spur_text = (f"Der orange Lauf erreicht die Packstation in {a.inst.T} Schritten **nicht**: er besucht {len(set(a.spur))} verschiedene Felder "
                 f"(Rückgabe dieses Laufs {ev.zahl(a.spur_rueckgabe)}).")
st.caption(
    f"Grüner Pfeil: wie der Experte; **roter Pfeil: andere Richtung als der Experte**; graues „?“: nie gesehenes Feld, die Tabelle wählt dort zufällig. "
    f"Auf den {len(auf_pfad)} Feldern des Expertenpfads (gelb) weicht der Lerner auf {len(falsch_auf_pfad)} ab oder wählt zufällig. " + spur_text
)

# --- 4. Ergebnis ----------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Treffer auf den Demonstrationen", ev.prozent(a.demo_treffer) if not np.isnan(a.demo_treffer) else "–", delta="Mittel über alle Paare", delta_color="off")
m2.metric("Pfadtrefferquote", ev.prozent(a.bew.pfadtreffer), delta="auf dem Weg des Experten", delta_color="off")
m3.metric("Regret", ev.zahl(a.bew.regret), delta=f"Experte {ev.zahl(a.bew.rueckgabe_experte)}, Lerner {ev.zahl(a.bew.rueckgabe_lerner)}", delta_color="off")

st.caption(
    "Ohne Rutschen sind die Demonstrationen (auch bei mehr Läufen) immer derselbe Weg des Experten: Treffer auf den Demonstrationen und Pfadtrefferquote sind dann dieselbe Zahl. "
    "Mit Rutschen zeigen die Läufe verschiedene Felder, und die beiden Zahlen können sich unterscheiden; eine Tabelle trifft die Demonstrationen trotzdem immer zu 100 %."
)

st.markdown("## ❓ Kernfrage: Wie viel verschenkt die gelernte Regel?")
kind, text = ev.verdict_lerner(settings.lerner_name, settings.laeufe, settings.rutschen, a.bew, a.demo_treffer)
getattr(st, kind)(text)

st.markdown("---")

# --- Experimente ----------------------------------------------------------------------------------------------------------------------------

inst40 = _instanzen(settings.groesse, settings.regal, settings.rutschen)
st.subheader("🔬 Experiment 1: Wann fällt ein Lerner aus?")
st.caption(
    f"{len(inst40)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}) mit der Kantenlänge, dem Regalanteil und dem Rutschen aus der Seitenleiste; "
    f"in jedem lernt der gewählte Lerner aus {settings.laeufe} {'Lauf' if settings.laeufe == 1 else 'Läufen'} des Experten. Ein **Ausfall** ist ein Regret über {B.AUSFALL_SCHWELLE:.0f} "
    "(eine Messkonvention dieser Demo, keine Größe aus der Literatur)."
)
zeilen40 = _streuung(settings.groesse, settings.regal, settings.rutschen, settings.lerner, settings.laeufe)
st.plotly_chart(build_streuung(zeilen40), width="stretch", key="streuung_chart")
kind, text = ev.verdict_streuung(zeilen40, settings.lerner_name, settings.laeufe, settings.rutschen)
getattr(st, kind)(text)

st.subheader("🔬 Experiment 2: Helfen mehr Demonstrationen?")
st.caption(
    f"Dieselben {len(inst40)} Labyrinthe; der gewählte Lerner ({settings.lerner_name}, Rutschen {settings.rutschen} %) lernt aus 1, 2, 3, 5, 8 und 11 Läufen des Experten."
)
reihe = _sweep_laeufe(settings.groesse, settings.regal, settings.rutschen, settings.lerner)
st.plotly_chart(build_laeufe(reihe), width="stretch", key="laeufe_chart")
kind, text = ev.verdict_laeufe(reihe, settings.lerner_name, settings.rutschen)
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Der Lerner folgt dem Experten auf jedem Feld seines Wegs** | Ein einziger falscher Schritt kann dazu führen, dass der Roboter die Packstation in der verfügbaren Zeit nicht erreicht; Experiment 1 zählt, wie oft das beim gewählten Lerner vorkommt (im Standardfall ein flacher Baum). Die Treffer auf den Demonstrationen zeigen das nicht: Tabelle und 1-NN treffen sie immer zu 100 %, weil der Experte auf jedem Feld immer dieselbe Richtung zeigt. | Nachfolger: Verteilungsverschiebung (warum ein Fehler so viel kostet) |
| **Die Demonstrationen zeigen die Felder, die der Lerner später braucht** | Mit Rutschen führt schon ein kleiner Fehler auf Felder, die der Experte nie zeigte; mit mehr Läufen sieht die Tabelle mehr Felder und fällt seltener aus (Experiment 2); dem flachen Baum helfen mehr Läufe dort nicht. | Nachfolger: DAgger (der Experte beschriftet die Felder, die der Lerner besucht) |
| **Die Rutsch-Wahrscheinlichkeit ist klein und bekannt** | Hier höchstens 20 %; die Demo sagt nichts über stärkeres Rauschen und nichts über einen Experten, der selbst Fehler macht. | – |
| **Der Experte ist deterministisch und eindeutig** | Mehrere gleich gute Wege löst der Experte immer nach demselben Gleichstand (Norden vor Osten vor Süden vor Westen). Ein Experte, der je nach Tag anders wählt, ist hier nicht untersucht. | Nachfolger: Vielgestaltiger Experte |
| **Der Experte ist das Ziel** | Der Regret misst den Abstand zum Experten, nicht zum bestmöglichen Ergebnis; er kann knapp unter 0 liegen, weil der Experte nur für abgezinste, nicht für genau T Schritte optimal ist. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind das Labyrinth als Modell (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$), der Experte $\pi^*$ und seine Demonstrationen
$\mathcal D = \{(s_i, a_i)\}$. Gesucht ist eine Regel $\hat\pi$, die auf möglichst vielen Feldern wie der Experte wählt und möglichst wenig Rückgabe verschenkt.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$ | Feld (Zustand) und Richtung (Aktion: Norden, Osten, Süden, Westen) |
| $P(t \mid s, a)$ | Wahrscheinlichkeit, von $s$ mit Richtung $a$ nach $t$ zu kommen (mit Rutschen $p$: Querrichtung je $p/2$; gegen Regal oder Rand bleibt der Roboter stehen) |
| $r(s, a)$ | erwartete Belohnung: $-1$ je Schritt, $+9$ beim Betreten der Packstation; dort bleibt der Roboter ohne weitere Belohnung |
| $T$ | Zahl der Schritte, hier $T = 4 \cdot (\text{Kantenlänge} + \text{Kantenlänge})$ |
| $\pi^*$, $\hat\pi$ | Experte und gelernte Regel; $\hat\pi(a \mid s)$ ist die Wahrscheinlichkeit der Richtung $a$ auf Feld $s$ |
| $d_t$ | Verteilung über die Felder nach $t$ Schritten |
| $J_T(\pi)$ | Rückgabe in $T$ Schritten |

**Der Experte** löst $V^*(s) = \max_a \big[ r(s,a) + \gamma \sum_t P(t \mid s,a)\, V^*(t) \big]$ mit $\gamma = 0{,}99$ per Value Iteration und wählt $\pi^*(s) = \arg\max_a Q^*(s,a)$
(bei Gleichstand die kleinste Richtungsnummer).

**Rückgabe, exakt.** $d_0$ ist der Start, $d_{t+1} = d_t \, P_\pi$ mit $P_\pi(s,t) = \sum_a \pi(a \mid s) P(t \mid s,a)$, und
$J_T(\pi) = \sum_{t=0}^{T-1} d_t \cdot r_\pi$ mit $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s,a)$. Nichts davon ist gewürfelt; zufällig sind nur Labyrinth, Demonstrationen und der gezeigte Lauf.

**Regret und Pfadtrefferquote.** $\text{Regret} = J_T(\pi^*) - J_T(\hat\pi)$. Mit $w(s) = \sum_{t<T} d^{\pi^*}_t(s)$ für alle Felder $s$ außer der Packstation ist
$\text{Pfadtrefferquote} = \sum_s w(s)\, \hat\pi(\pi^*(s) \mid s) \,/\, \sum_s w(s)$. Die **Treffer auf den Demonstrationen** sind der Mittelwert von $\hat\pi(a_i \mid s_i)$ über alle Paare in $\mathcal D$.

**Handbeispiel.** Gang aus vier Feldern 0, 1, 2, 3 (Ziel: 3), ohne Rutschen, $T = 4$. Der Experte geht Osten, Osten, Osten und erhält $-1 - 1 + 9 = +7$.
Ein Lerner, der nur auf Feld 1 nach Westen geht, erhält $-1 - 1 - 1 - 1 = -4$ (0 → 1 → 0 → 1 → 0): Regret $11$, Pfadtrefferquote $2/3$. Ein falscher Schritt, und das Ziel wird nie erreicht.

**Literatur.** S. Ross, G. Gordon, J. A. Bagnell: *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011 (arXiv:1011.0686), Abschnitt 2.1:
Verhaltensklonen ist überwachtes Lernen auf der Zustandsverteilung des Experten.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
