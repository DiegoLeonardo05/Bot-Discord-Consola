class TestSmokeImports:
    def test_import_bot_no_model(self):
        import bot
        assert bot is not None

    def test_import_dashboard_no_model(self):
        import dashboard
        assert dashboard is not None
