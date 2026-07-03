from dashboard.formatters import format_timestamp, format_score, categories_to_text


class TestFormatTimestamp:
    def test_none(self):
        assert format_timestamp(None) == "N/D"

    def test_empty_string(self):
        assert format_timestamp("") == "N/D"

    def test_invalid_string(self):
        assert format_timestamp("not a date") == "N/D"

    def test_iso_format(self):
        result = format_timestamp("2026-05-28T04:54:26.031429+00:00")
        assert result == "2026-05-28 04:54"

    def test_iso_no_tz(self):
        result = format_timestamp("2026-05-28T04:54:26")
        assert result == "2026-05-28 04:54"

    def test_simple_format(self):
        result = format_timestamp("2026-05-28 04:54:26")
        assert result == "2026-05-28 04:54"

    def test_integer_timestamp(self):
        result = format_timestamp(1716868466)
        assert "2024" in result or "2025" in result or "2026" in result

    def test_float_timestamp(self):
        result = format_timestamp(1716868466.5)
        assert result != "N/D"

    def test_invalid_number(self):
        assert format_timestamp(99999999999999999) == "N/D"

    def test_list_input(self):
        assert format_timestamp([1, 2]) == "N/D"


class TestFormatScore:
    def test_none(self):
        assert format_score(None) == "N/D"

    def test_float(self):
        assert format_score(0.87) == "0.87"

    def test_int(self):
        assert format_score(1) == "1.00"

    def test_string_number(self):
        assert format_score("0.55") == "0.55"

    def test_invalid_string(self):
        assert format_score("abc") == "N/D"

    def test_zero(self):
        assert format_score(0) == "0.00"

    def test_list_input(self):
        assert format_score([1]) == "N/D"


class TestCategoriesToText:
    def test_none(self):
        assert categories_to_text(None) == "N/D"

    def test_empty_list(self):
        assert categories_to_text([]) == "N/D"

    def test_single(self):
        assert categories_to_text(["toxic"]) == "toxic"

    def test_multiple(self):
        assert categories_to_text(["toxic", "insult"]) == "toxic, insult"

    def test_string(self):
        assert categories_to_text("toxic") == "toxic"

    def test_empty_string(self):
        assert categories_to_text("") == "N/D"

    def test_int_input(self):
        assert categories_to_text(42) == "N/D"
