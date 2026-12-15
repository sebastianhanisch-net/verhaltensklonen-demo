"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labyrinth import aus_waenden  # noqa: E402


@pytest.fixture
def gang():
    """Gang aus vier Feldern 0, 1, 2, 3 (Start 0, Ziel 3), ohne Rutschen. Handrechnung: Experte Osten, Osten, Osten, bei T = 4 Rückgabe -1 -1 +9 = 7."""
    return aus_waenden(np.zeros((1, 4), dtype=bool), 0.0)


@pytest.fixture
def gang_rutschen():
    """Derselbe Gang mit Rutschen p = 0,2: Querrichtungen führen gegen die Wand, der Roboter bleibt stehen."""
    return aus_waenden(np.zeros((1, 4), dtype=bool), 0.2)
