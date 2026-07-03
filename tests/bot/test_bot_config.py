import os
import pytest

from bot.config import Config, ConfigError


def test_config_loads_required_vars(mock_env_vars):
    cfg = Config()
    cfg.load()
    assert cfg.discord_token == "test_token_12345"
    assert cfg.mod_log_channel_id == 123456789
    assert cfg.mod_role_ids == [111111111, 222222222]


def test_config_dry_run_default_true(mock_env_vars):
    cfg = Config()
    cfg.load()
    assert cfg.dry_run is True


def test_config_operational_defaults_without_optional_env(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "test")
    monkeypatch.setenv("MOD_LOG_CHANNEL_ID", "123")
    monkeypatch.setenv("MOD_ROLE_IDS", "111")
    monkeypatch.delenv("DRY_RUN", raising=False)
    monkeypatch.delenv("DELETE_ON_SEVERITY", raising=False)
    monkeypatch.delenv("WARN_DM_ON_SEVERITY", raising=False)
    monkeypatch.delenv("TIMEOUT_ON_SEVERITY", raising=False)

    cfg = Config()
    cfg.load()

    assert cfg.dry_run is True
    assert cfg.delete_on_severity == "MEDIO"
    assert cfg.warn_dm_on_severity == "ADVERTENCIA"
    assert cfg.timeout_on_severity == "CRÍTICO"


def test_config_dry_run_false(mock_env_vars, monkeypatch):
    monkeypatch.setenv("DRY_RUN", "false")
    cfg = Config()
    cfg.load()
    assert cfg.dry_run is False


def test_config_missing_token_raises(monkeypatch):
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    monkeypatch.setenv("MOD_LOG_CHANNEL_ID", "123")
    monkeypatch.setenv("MOD_ROLE_IDS", "111")
    cfg = Config()
    with pytest.raises(ConfigError, match="DISCORD_TOKEN"):
        cfg.load()


def test_config_missing_mod_log_channel_raises(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "test")
    monkeypatch.delenv("MOD_LOG_CHANNEL_ID", raising=False)
    monkeypatch.setenv("MOD_ROLE_IDS", "111")
    cfg = Config()
    with pytest.raises(ConfigError, match="MOD_LOG_CHANNEL_ID"):
        cfg.load()


def test_config_missing_mod_role_ids_raises(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "test")
    monkeypatch.setenv("MOD_LOG_CHANNEL_ID", "123")
    monkeypatch.delenv("MOD_ROLE_IDS", raising=False)
    cfg = Config()
    with pytest.raises(ConfigError, match="MOD_ROLE_IDS"):
        cfg.load()


def test_config_repr_does_not_expose_token(mock_env_vars):
    cfg = Config()
    cfg.load()
    repr_str = repr(cfg)
    assert "test_token_12345" not in repr_str


def test_config_optional_vars(mock_env_vars, monkeypatch):
    monkeypatch.setenv("IGNORED_CHANNEL_IDS", "111,222,333")
    monkeypatch.setenv("IGNORED_ROLE_IDS", "444,555")
    monkeypatch.setenv("DISCORD_GUILD_ID", "999888777")
    cfg = Config()
    cfg.load()
    assert cfg.ignored_channel_ids == [111, 222, 333]
    assert cfg.ignored_role_ids == [444, 555]
    assert cfg.discord_guild_id == 999888777


def test_config_invalid_int_raises(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "test")
    monkeypatch.setenv("MOD_LOG_CHANNEL_ID", "not_a_number")
    monkeypatch.setenv("MOD_ROLE_IDS", "111")
    cfg = Config()
    with pytest.raises(ConfigError):
        cfg.load()
