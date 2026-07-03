import re

from dashboard.theme import RISK_COLORS, RISK_EMOJIS, RISK_LABELS


class TestRiskColors:
    def test_contains_all_levels(self):
        for key in ("SIN INCIDENTE", "BAJO", "MEDIO", "ALTO", "CRÍTICO"):
            assert key in RISK_COLORS

    def test_all_hex_valid(self):
        hex_pattern = re.compile(r"^#[0-9A-Fa-f]{6}$")
        for key, color in RISK_COLORS.items():
            assert hex_pattern.match(color), f"{key} has invalid hex: {color}"

    def test_exact_keys(self):
        assert set(RISK_COLORS.keys()) == {
            "NULO",
            "ADVERTENCIA",
            "BAJO",
            "MEDIO",
            "ALTO",
            "CRÍTICO",
            "SIN INCIDENTE",
        }


class TestRiskEmojis:
    def test_contains_all_levels(self):
        for key in ("SIN INCIDENTE", "BAJO", "MEDIO", "ALTO", "CRÍTICO"):
            assert key in RISK_EMOJIS


class TestRiskLabels:
    def test_contains_all_levels(self):
        for key in ("SIN INCIDENTE", "BAJO", "MEDIO", "ALTO", "CRÍTICO"):
            assert key in RISK_LABELS
