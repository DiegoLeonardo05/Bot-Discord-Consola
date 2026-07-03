import html
from dashboard.theme import RISK_COLORS, RISK_EMOJIS, RISK_LABELS


def risk_badge_markdown(risk: str) -> str:
    if not risk or not isinstance(risk, str):
        return '<span style="color: #888;">N/D</span>'
    if risk not in RISK_COLORS:
        return '<span style="color: #888;">N/D</span>'
    color = RISK_COLORS[risk]
    emoji = RISK_EMOJIS.get(risk, "")
    label = html.escape(str(RISK_LABELS.get(risk, risk)))
    return (
        f'<span style="background-color: {color}; color: white; '
        f'padding: 2px 10px; border-radius: 4px; font-weight: bold;">'
        f'{emoji} {label}</span>'
    )
