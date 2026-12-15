"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Verdikt je Preset."""

import vkl_constants as C
import vkl_evaluation as ev
import vkl_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert ev.Settings(**C.PRESETS[first]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_lerner_index_und_namen_passen_zusammen():
    assert len(C.LERNER_NAMEN) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(lerner=i).art for i in range(10)] == ["Tabelle", "1-NN"] + ["Baum"] * 8
    assert [ev.Settings(lerner=i).tiefe for i in range(2, 10)] == list(range(1, 9))
    assert C.LERNER_NAMEN[4] == "Baum, Tiefe 3" and C.LERNER_NAMEN[6] == "Baum, Tiefe 5"


def test_jedes_preset_zeigt_den_beschriebenen_lerner_und_die_beschriebene_zahl_der_laeufe():
    namen = {name: ev.Settings(**p) for name, p in C.PRESETS.items()}
    assert namen["Standardfall: flacher Baum, ein Lauf"].lerner_name == "Baum, Tiefe 3"
    assert namen["Tabelle, ein Lauf"].lerner_name == "Tabelle" and namen["Tabelle, ein Lauf"].rutschen == 0
    assert namen["Tieferer Baum (Tiefe 5), ein Lauf"].lerner_name == "Baum, Tiefe 5"
    assert namen["Mit Rutschen (10 %): Tabelle, ein Lauf"].rutschen == 10 and namen["Mit Rutschen (10 %): Tabelle, ein Lauf"].laeufe == 1
    assert namen["Mit Rutschen (10 %): Tabelle, 11 Läufe"].rutschen == 10 and namen["Mit Rutschen (10 %): Tabelle, 11 Läufe"].laeufe == 11


def test_jedes_preset_liefert_ein_verdikt_ohne_fehler_und_ohne_nan():
    for name, preset in C.PRESETS.items():
        s = ev.Settings(**preset)
        a = ev.analysiere(s)
        kind, text = ev.verdict_lerner(s.lerner_name, s.laeufe, s.rutschen, a.bew, a.demo_treffer)
        assert kind in {"success", "info", "warning"} and "nan" not in text, name
