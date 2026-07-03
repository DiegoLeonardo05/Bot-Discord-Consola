from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Any


@dataclass
class ModerationResult:
    timestamp: str
    user_id: str
    username: str
    channel_id: str
    channel_name: str
    text_original: str
    text_normalized: str
    scores: Dict[str, float]
    categorias: List[str]
    nivel_riesgo: str
    accion: str
    ofuscacion: bool = False
    spanglish: bool = False
    doble_sentido: List[Any] = field(default_factory=list)
    humor_negro: Tuple[bool, str] = (False, "")
    nuevas_palabras_aprendidas: List[str] = field(default_factory=list)
    advertencia_dm: str = ""
    advertencias_acum: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["humor_negro"] = list(self.humor_negro)
        return data
