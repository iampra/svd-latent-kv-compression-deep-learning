from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    model_id: str
    revision: str
    sequence_length: int = 1024
    calibration_sequences: int = 8
    seeds: tuple = (0, 1, 2)
    budget_fractions: tuple = (0.75, 0.5, 0.25)
    dtype: str = "bfloat16"
    latent_dtype: str = "float32"
    rank_fractions: tuple = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id is required")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be an immutable 40-character Hub commit SHA")
        if type(self.sequence_length) is not int or self.sequence_length < 2:
            raise ValueError("sequence_length must be at least two")
        if type(self.calibration_sequences) is not int or self.calibration_sequences < 1:
            raise ValueError("calibration_sequences must be positive")
        if not self.seeds or any(type(s) is not int or s < 0 for s in self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct nonnegative integers")
        for name in ("budget_fractions", "rank_fractions"):
            values = getattr(self, name)
            if not values or any(type(x) not in (int, float) or not 0 < x <= 1 for x in values) or len(set(values)) != len(values):
                raise ValueError(f"{name} must contain distinct fractions in (0, 1]")
        if 1.0 not in self.rank_fractions:
            raise ValueError("rank_fractions must include full rank")
        for value in (self.dtype, self.latent_dtype):
            if value not in {"float32", "float16", "bfloat16"}:
                raise ValueError(f"Unsupported dtype {value}")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for field in ("seeds", "budget_fractions", "rank_fractions"):
            if field in data:
                data[field] = tuple(data[field])
        return cls(**data)

    def to_dict(self):
        return asdict(self)
