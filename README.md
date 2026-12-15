# Verhaltensklonen: Nachahmen aus Beispielen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-verhaltensklonen-demo.streamlit.app/)**

Erstes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Ein **Lagerroboter im Labyrinth** aus Regalen soll einen **Experten** nachahmen, der den kürzesten Weg zur Packstation kennt. Der Lerner sieht nur Paare **(Feld, Richtung)** des Experten, keine Belohnung,
und macht daraus eine Regel „Feld → Richtung“: eine **Tabelle**, **1-NN** (nächster bekannter Nachbar) oder ein **flacher Entscheidungsbaum** (Tiefe 1 bis 8). Die Demo zeigt, **was die gelernte Regel
gegenüber dem Experten verschenkt (Regret)** und wie oft sie auf dem Weg des Experten dieselbe Richtung wählt (**Pfadtrefferquote**). Nachfolger in der Reihe sind Verteilungsverschiebung und DAgger.

## Warum dieses Problem

Verhaltensklonen ist überwachtes Lernen auf den Zuständen, die der Experte besucht (Ross, Gordon und Bagnell 2011, Abschnitt 2.1). Das klingt harmlos, und für Tabelle und 1-NN ist es ohne Rutschen auch harmlos.
Die Kernfrage der Demo ist, **woran man erkennt, ob die gelernte Regel taugt**: Die Treffer auf den Demonstrationen selbst zeigen es nicht (Tabelle und 1-NN treffen sie immer zu 100 %, weil der Experte auf jedem Feld immer dieselbe Richtung zeigt), der Regret im Betrieb schon.
Schon ein einziger falscher Schritt auf dem Weg des Experten kann dazu führen, dass der Roboter die Packstation in der verfügbaren Zeit nicht mehr erreicht (im Standardfall der App: Regret 72,00, Rückgabe −80 statt −8).

## Modell

Raster der Kantenlänge 6 bis 12 (Standard 10), Start unten links, Packstation oben rechts, jedes Feld ist mit einer Wahrscheinlichkeit von 10 bis 35 % (Standard 22 %) ein Regal, der tatsächliche Anteil schwankt also von Labyrinth zu Labyrinth. Das Labyrinth wird aus dem Zufalls-Seed gezogen und neu gezogen,
bis die Packstation erreichbar ist; nur erreichbare Felder sind Zustände. Vier Richtungen (Norden, Osten, Süden, Westen); gegen Regal oder Rand bleibt der Roboter stehen. **Rutschen** mit der Wahrscheinlichkeit *p*
(Regler 0 bis 20 %, Standard 0): Der Roboter läuft mit je *p*/2 in eine der beiden Querrichtungen. Belohnung −1 je Schritt, +9 beim Betreten der Packstation; dort bleibt er ohne weitere Belohnung.
Horizont *T* = 4 · (Kantenlänge + Kantenlänge), im Standard 80 Schritte. Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Experte:** Value Iteration mit γ = 0,99 (`experte.py`), stationär und deterministisch; bei Gleichstand gilt die Richtung mit dem kleinsten Index (Norden vor Osten vor Süden vor Westen).
  Dieselbe Rechenregel wie in der Demo `value-iteration-demo` (Q = R + γ · P · V, V = max Q, gierige Richtung mit festem Gleichstand), aber eine eigene Datei mit eigenen Toleranzen. Der Experte ist für genau *T* Schritte nicht exakt optimal (Abzinsung mit γ und Gleichstandstoleranz); ein Regret knapp unter 0 wäre deshalb möglich, trat in den 540 geprüften Fällen aber nicht auf.
* **Demonstrationen:** Läufe des Experten bis zur Packstation (höchstens *T* Schritte); jeder Schritt ist ein Paar (Feld, Richtung). Der Regler „Läufe des Experten“ legt fest, aus wie vielen Läufen der Lerner lernt.
* **Lerner** (`lerner.py`, nur numpy): *Tabelle*: häufigste gezeigte Richtung je gesehenem Feld, auf nie gesehenen Feldern jede Richtung mit Wahrscheinlichkeit 1/4. *1-NN*: auf einem nie gesehenen Feld die Regel des nächsten gesehenen Felds
  (Manhattan-Abstand der Zellen). *Baum*: Entscheidungsbaum auf den Merkmalen Zeile und Spalte, Aufteilung nach kleinster gewichteter Gini-Unreinheit.
* **Bewertung, exakt** (`bewertung.py`): Die Rückgabe wird aus der fortgeschriebenen Zustandsverteilung berechnet, nicht aus einer Stichprobe. Zufällig sind nur das Labyrinth, die Demonstrationen und der gezeigte Lauf des Lerners (Zufallsquelle SplitMix64, `vkl_rng.py`).
  **Regret** = Rückgabe des Experten minus Rückgabe des Lerners. **Pfadtrefferquote** = Anteil der Schritte vor dem Ziel, die der Experte läuft, in denen der Lerner dieselbe Richtung wählt (erwartet, gewichtet mit den Besuchen des Experten).
  **Ausfall** = Regret über 5: eine Messkonvention dieser Demo (der Experte erzielt in 37 der 40 festen 10 × 10-Labyrinthe −8, siehe Befunde), keine Größe aus der Literatur.
* **Experimente:** Experiment 1 und 2 laufen über 40 feste Labyrinthe (Zufalls-Seeds 100000 bis 100039) mit den Einstellungen der Seitenleiste; die Zählung nennt immer Lerner, Läufe, Rutschen und die Zahl der Labyrinthe.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), ein Lauf des Experten. „Weitere Mengen“ sind je 40 Labyrinthe mit den Seeds 200000 bis 200039 und 300000 bis 300039.
Alle Zahlen stammen aus `tests/test_claims.py` (Zählungen exakt, Mediane in der gedruckten Genauigkeit) bzw. `tests/test_literatur_imitation.py`.

| Frage | Befund | Test |
|---|---|---|
| Was erzielt der Experte (ohne Rutschen)? | Weg von 18 Schritten in 37 der 40 Labyrinthe (Rückgabe −8), von 20 Schritten in 2 (−10), von 22 in 1 (−12); Median −8. | `test_experte_rueckgabe_ohne_rutschen` |
| Reicht ein Lauf ohne Rutschen für Tabelle und 1-NN? | Ja: **0 von 40 Ausfällen**, Regret 0 und Pfadtrefferquote 100 % in allen 40 Labyrinthen (ebenso in beiden weiteren Mengen). | `test_tabelle_und_1nn_fallen_ohne_rutschen_nie_aus` |
| Und ein flacher Baum? (ohne Rutschen, ein Lauf) | Baum Tiefe 3: **31 von 40 Ausfällen** (Median der Pfadtrefferquote 89,4 %, Median des Regrets 72,00). Baum Tiefe 5: **13 von 40** (Median 100 %, Regret 0,00). In den beiden weiteren Mengen: Tiefe 3 22 und 30 von 40, Tiefe 5 8 und 9 von 40. Ein Regret von 72,00 entspricht einer Rückgabe von −80: Der Lerner erreicht das Ziel in den 80 Schritten nicht. | `test_baum_ohne_rutschen_ausfaelle_und_mediane`, `test_baum_ohne_rutschen_stabilitaet_ueber_drei_mengen` |
| Woher kommt der Ausfall? | Ohne einen Fehler auf dem Weg des Experten fiel kein Baum aus: Tiefe 3 **0 von 8**, Tiefe 5 **0 von 26** Ausfällen. Mit mindestens einem Fehler auf dem Weg: Tiefe 3 **31 von 32**, Tiefe 5 **13 von 14**. In allen drei Mengen gab es ohne Pfadfehler keinen Ausfall. | `test_ohne_fehler_auf_dem_pfad_gibt_es_keinen_ausfall_mit_fehler_fast_immer` |
| Mit Rutschen (10 %), ein Lauf? | Ausfälle: Tabelle **38 von 40**, 1-NN **34 von 40**, Baum Tiefe 3 **39 von 40**, Baum Tiefe 5 **27 von 40**. Die Tabelle trifft dabei die Demonstrationen zu 100 % (Median der Pfadtrefferquote 91,0 %, Median des Regrets 7,73). In den weiteren Mengen: Tabelle 38 und 35, 1-NN 34 und 34, Tiefe 3 36 und 36, Tiefe 5 24 und 20. | `test_mit_rutschen_ein_lauf_ausfaelle`, `test_mit_rutschen_tabelle_ein_lauf_mediane_und_demonstrationen` |
| Helfen mehr Läufe? (Tabelle, 10 % Rutschen) | Ausfälle bei 1, 2, 3, 5, 8 und 11 Läufen: **38, 23, 16, 9, 3 und 1** von 40; Median des Regrets von 7,73 auf 2,02. Weitere Mengen: 38, 27, 18, 11, 6, 0 und 35, 23, 18, 10, 1, 0. | `test_mehr_laeufe_tabelle_mit_rutschen`, `test_mehr_laeufe_stabilitaet_tabelle` |
| Und dem flachen Baum? (10 % Rutschen) | Tiefe 3: 39 Ausfälle bei einem Lauf, 40 bei elf (weitere Mengen: 36 auf 34 und 36 auf 36). Tiefe 5 (nur Hauptmenge): 27, 25, 27, 23, 25, 24 Ausfälle bei 1, 2, 3, 5, 8, 11 Läufen, die Zählung bleibt also in etwa gleich; der Median des Regrets sinkt von 19,64 auf 9,20, aber nicht gleichmäßig. | `test_mehr_laeufe_helfen_dem_flachen_baum_nicht`, `test_baum_tiefe_5_mit_rutschen_zaehlungen_ueber_laeufe` |
| Hält die Schranke von Ross et al. (2011), Theorem 2.2? | Regret ≤ *u* · *T* · ε hielt in **320 von 320** Fällen (40 Labyrinthe × Rutschen 0 und 10 % × Tabelle, 1-NN, Baum Tiefe 3 und 5, ein Lauf). Dabei ist *u* = 11 in allen 40 Labyrinthen ohne Rutschen (*u*/*T* = 0,1375); mit 10 % Rutschen liegt *u*/*T* zwischen 0,116 und 0,124. | `test_schranke_von_ross_et_al_haelt_in_320_faellen`, `test_u_ist_ohne_rutschen_in_allen_40_labyrinthen_gleich_11` |

Weitere Eigenschaften (alle getestet, ohne eigene Zahl): Ohne Rutschen ändern weitere Läufe die Menge der Demonstrationen nicht; eine Tabelle mit allen Feldern hat Regret 0; Reihenfolge und Verdopplung der Daten ändern die gelernte Regel nicht;
positive Skalierung der Belohnung (getestet mit dem Faktor 2) ändert den Experten nicht und skaliert den Regret; für sehr kleine Faktoren ist das nicht getestet, denn die Toleranzen im Code sind absolute.

## Ehrliche Grenzen

* **Ein Labyrinthtyp, ein Experte, drei Lerner.** Die Zahlen gelten für 10 × 10, 22 % Regale und die genannten Zufalls-Seeds; die Zählungen schwanken zwischen den drei Mengen (Baum Tiefe 3 ohne Rutschen: 22 bis 31 von 40, Tiefe 5: 8 bis 13). Sie zeigen eine Größenordnung, keine feste Rate. Signifikanztests gibt es nicht.
* **„Ausfall“ ist eine Messkonvention** (Regret über 5), kein Maß aus der Literatur. Mit Rutschen hängen die Zählungen stark an der Schwelle (Tabelle, 10 % Rutschen, ein Lauf: 38 von 40 bei Schwelle 5, 14 von 40 bei Schwelle 10); ohne Rutschen bleiben sie für Baum Tiefe 3 und 5 bei jeder Schwelle von 1 bis 60 gleich, weil der Regret dort fast immer 0 oder rund 70 ist (`test_ausfallzaehlung_haengt_mit_rutschen_an_der_schwelle_und_ohne_nicht`).
* **Die Ursache wird nicht erklärt.** Dass ein einzelner Fehler so viel kostet, ist hier gemessen (Regret bis 72,00, Ausfall nur mit Pfadfehler), aber nicht hergeleitet; das bleibt dem Nachfolger über die Verteilungsverschiebung vorbehalten.
* **Die Schranke von Ross et al. ist hier locker:** Der Regret liegt im Test weit unter *u* · *T* · ε (die Prüfung zeigt, dass sie hält, nicht wie dicht). Der Satz selbst wurde nicht nachgerechnet; die Theoremnummer stammt aus der arXiv-Fassung und kann in der Druckfassung abweichen.
* **Der Experte ist das Ziel**, nicht das Optimum für genau *T* Schritte (er rechnet mit γ = 0,99); ein Regret knapp unter 0 wäre möglich (Abzinsung, Gleichstandstoleranz), trat in den 540 geprüften Fällen mit Rutschen 0, 10 und 20 % aber nicht auf.
* **Rutschen nur bis 20 %**, nur ein Experte, der nie rutscht aus eigener Wahl; kein verrauschter Experte.
* **Zufallsquelle SplitMix64** (eigene Implementierung statt `random` oder numpy-Zufall): ausgelegt darauf, dass ein Zufalls-Seed auf Windows und Linux dieselben Labyrinthe und Demonstrationen liefert.

## Verifikation

Die Suite hat 262 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): Gang aus vier Feldern mit Experte (Rückgabe +7), Lerner mit einem Fehler (Rückgabe −4, Regret 11, Pfadtrefferquote 2/3, *u* = 11), Rutschen *p* = 0,2 (Rückgabe 4,704), Tabelle, 1-NN und Baum von Hand.
* **Orakel** (`tests/test_oracle_verhaltensklonen.py`): Rückgabe gegen Pfadaufzählung und unabhängige Monte-Carlo-Simulation, Pfadtrefferquote und Pfadfehler gegen Aufzählung, Experte gegen Bellman-Residuum, Policy Iteration und alle 64 Politiken im 2 × 2-Labyrinth,
  Tabelle gegen Experten, erste Baumaufteilung gegen reine Python-Schwellensuche, *u* gegen Rekursion.
* **Literatur** (`tests/test_literatur_imitation.py`): Theorem 2.2 aus Ross, Gordon und Bagnell (2011) an 320 Fällen.
* **Eigenschaften** (`tests/test_eigenschaften_verhaltensklonen.py`), **Randfälle** (`tests/test_edge_cases.py`), **Verdikte** (`tests/test_verdicts.py`), **Zahlen der README** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Lerner, alle Minima und alle Maxima zugleich), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Pfadtrefferquote, Fehlerraten, *u* (exakt aus Zustandsverteilungen) |
| `experte.py` | Value Iteration, Experte, Bellman-Residuum |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `vkl_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `vkl_evaluation.py` | Analyse eines Labyrinths, Messreihen über feste Labyrinthe, Verdikte |
| `vkl_layout.py` | Fester Kopf (Stylesheet) |
| `vkl_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `vkl_rng.py` | Zufallsquelle SplitMix64 |
| `vkl_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tests/` | Handrechnung, Orakel, Literatur, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **DAgger und die Erklärung der Verteilungsverschiebung** sind Aufgabe der Nachfolger in der Reihe; hier steht nur die Messung.
* **Neuronale Netze, kontinuierliche Zustände, Bilder:** Die Lerner sind bewusst klein; es geht nicht um den besten Klassifikator, sondern um das, was hinter der Trefferquote steckt.
* **Lernen aus Belohnung und Off-Policy-Auswertung:** anderes Problem (siehe Reinforcement-Learning-Linie, `value-iteration-demo`, und `off-policy-demo`).
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
