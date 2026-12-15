"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 6, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Anteil der Regale in Prozent der Zellen
SEED_MAX, DEFAULT_SEED = 999999, 1
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 0      # Rutschwahrscheinlichkeit p in Prozent
LAEUFE_MIN, LAEUFE_MAX, DEFAULT_LAEUFE = 1, 11, 1            # Zahl der Experten-Läufe, aus denen gelernt wird

# Lerner als Index (damit der Permalink eine Zahl ist): 0 Tabelle, 1 1-NN, 2 bis 9 Baum der Tiefe 1 bis 8
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 9, 4

SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe aller Streuungs-Messungen: nie ein einzelner Seed als Befund
LAEUFE_SWEEP = (1, 2, 3, 5, 8, 11)                            # Zahl der Experten-Läufe im Experiment „mehr Demonstrationen“
DEMO_SEED_VERSATZ = 1_000_000                                 # die Demonstrationen eines Labyrinths ziehen aus Zufalls-Seed + Versatz
LAUF_SEED_VERSATZ = 2_000_000                                 # der gezeigte Lernerlauf zieht aus Zufalls-Seed + doppeltem Versatz

COLOR_RICHTIG = "#2F6B65"
COLOR_FALSCH = "#C0392B"
COLOR_UNBEKANNT = "#8a8a8a"
COLOR_EXPERTE = "#1f3a5f"
COLOR_SPUR = "#E67E22"
COLOR_LINE = "#4c78a8"
COLOR_REGAL = "#8d6e63"
COLOR_FREI = "#f4f1ea"
COLOR_PFAD = "#fbe7a1"
COLOR_UNERREICHBAR = "#cfcfcf"

PRESETS = {
    "Standardfall: flacher Baum, ein Lauf": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 4,
    },
    "Tabelle, ein Lauf": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 0,
    },
    "Tieferer Baum (Tiefe 5), ein Lauf": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 6,
    },
    "Mit Rutschen (10 %): Tabelle, ein Lauf": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "laeufe": 1, "lerner": 0,
    },
    "Mit Rutschen (10 %): Tabelle, 11 Läufe": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "laeufe": 11, "lerner": 0,
    },
}
PRESET_HELP = {
    "Standardfall: flacher Baum, ein Lauf": "Ein Entscheidungsbaum der Tiefe 3 lernt aus einem einzigen Lauf des Experten, ohne Rutschen. Die Karte zeigt, wo er vom Experten abweicht.",
    "Tabelle, ein Lauf": "Die Tabelle merkt sich je besuchtem Feld die Aktion des Experten, ohne Rutschen und mit einem Lauf: auf dem Pfad des Experten gibt es keinen Fehler.",
    "Tieferer Baum (Tiefe 5), ein Lauf": "Wie der Standardfall, aber mit einem Baum der Tiefe 5: mehr Blätter, also meist weniger Fehler auf dem Pfad.",
    "Mit Rutschen (10 %): Tabelle, ein Lauf": "Der Roboter rutscht in 10 % der Schritte zur Seite. Ein einziger Lauf zeigt nur einen Teil der Felder, die der Experte später braucht.",
    "Mit Rutschen (10 %): Tabelle, 11 Läufe": "Wie zuvor, aber der Lerner sieht 11 Läufe des Experten und damit mehr der Felder, auf die ihn das Rutschen führt.",
}

# Plain-Texte der App, die auch die README nennt (Test: tests/test_claims.py sucht sie dort)
LERNER_NAMEN = ("Tabelle", "1-NN") + tuple(f"Baum, Tiefe {d}" for d in range(1, 9))
