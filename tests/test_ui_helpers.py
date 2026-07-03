from dashboard.ui_helpers import risk_badge_markdown
from dashboard.theme import RISK_COLORS


class TestRiskBadgeMarkdown:
    def test_alto_contains_color(self):
        result = risk_badge_markdown("ALTO")
        assert RISK_COLORS["ALTO"] in result

    def test_alto_contains_label(self):
        result = risk_badge_markdown("ALTO")
        assert "Alto" in result

    def test_nulo(self):
        result = risk_badge_markdown("NULO")
        assert RISK_COLORS["NULO"] in result
        assert "Nulo" in result

    def test_medio(self):
        result = risk_badge_markdown("MEDIO")
        assert RISK_COLORS["MEDIO"] in result

    def test_bajo(self):
        result = risk_badge_markdown("BAJO")
        assert RISK_COLORS["BAJO"] in result

    def test_none(self):
        result = risk_badge_markdown(None)
        assert "N/D" in result

    def test_empty_string(self):
        result = risk_badge_markdown("")
        assert "N/D" in result

    def test_unknown_risk(self):
        result = risk_badge_markdown("DESCONOCIDO")
        assert "DESCONOCIDO" not in result
        assert "N/D" in result

    def test_unknown_risk_with_html_injection(self):
        payload = "<script>alert(1)</script>"
        result = risk_badge_markdown(payload)
        assert "<script>" not in result
        assert "N/D" in result

    def test_returns_html(self):
        result = risk_badge_markdown("ALTO")
        assert "<span" in result
        assert "</span>" in result
