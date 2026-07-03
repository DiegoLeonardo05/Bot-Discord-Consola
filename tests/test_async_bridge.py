import asyncio
import sys

import pytest

from core.analyzer import analyze_message
from core.models import ModerationResult


@pytest.mark.asyncio
async def test_to_thread_funciona(sample_user):
    result = await asyncio.to_thread(
        analyze_message,
        "eres un idiota",
        sample_user["user_id"],
        sample_user["username"],
        sample_user["channel_id"],
        sample_user["channel_name"],
    )
    assert isinstance(result, ModerationResult)
    assert result.nivel_riesgo in ("ALTO", "CRÍTICO")


@pytest.mark.asyncio
async def test_to_thread_no_bloquea_loop(sample_user):
    async def run_analysis(text):
        return await asyncio.to_thread(
            analyze_message,
            text,
            sample_user["user_id"],
            sample_user["username"],
            sample_user["channel_id"],
            sample_user["channel_name"],
        )

    texts = [
        "hola mundo",
        "eres un idiota",
        "qué buen día",
        "pendejo de mierda",
        "gracias por todo",
    ]

    results = await asyncio.gather(*[run_analysis(t) for t in texts])
    assert len(results) == len(texts)
    assert all(isinstance(r, ModerationResult) for r in results)


@pytest.mark.asyncio
async def test_motor_es_thread_safe_para_lectura(sample_user):
    async def run_clean_analysis(text, idx):
        return await asyncio.to_thread(
            analyze_message,
            text,
            f"{sample_user['user_id']}_{idx}",
            f"{sample_user['username']}_{idx}",
            sample_user["channel_id"],
            sample_user["channel_name"],
        )

    results = await asyncio.gather(*[
        run_clean_analysis("hola buen día", i) for i in range(5)
    ])

    assert len(results) == 5
    assert all(r.nivel_riesgo == "NULO" for r in results)


def test_no_importa_discord():
    import core.analyzer
    import core.models
    import core.nlp
    import core.classifier
    import core.risk

    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("core."):
            mod = sys.modules[mod_name]
            if hasattr(mod, "__file__") and mod.__file__:
                import ast
                with open(mod.__file__, encoding="utf-8") as f:
                    tree = ast.parse(f.read())
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        if isinstance(node, ast.ImportFrom) and node.module and "discord" in node.module:
                            pytest.fail(f"core module {mod_name} imports discord")
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                if "discord" in alias.name:
                                    pytest.fail(f"core module {mod_name} imports discord")
