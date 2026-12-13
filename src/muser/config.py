import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    width: int = 32
    heads: int = 4
    layers: int = 2
    interests: int = 4
    dropout: float = 0.1
    temperature: float = 0.07
    orth_weight: float = 0.01
    max_history: int = 512
    recent: int = 8
    middle_end: int = 32
    middle_stride: int = 16
    early_stride: int = 64
    next_k: int = 2
    negatives: int = 12
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    warmup: int = 5
    train_stride: int = 3

    def __post_init__(self):
        for key in (
            "width",
            "heads",
            "layers",
            "interests",
            "max_history",
            "middle_stride",
            "early_stride",
            "next_k",
            "negatives",
            "batch_size",
            "train_stride",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("recent", "middle_end", "warmup"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.recent > self.middle_end or self.width % self.heads:
            raise ValueError("require recent <= middle_end and width divisible by heads")
        for key in ("temperature", "learning_rate", "weight_decay", "orth_weight", "dropout"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key}")
        if self.temperature == 0 or self.learning_rate == 0 or self.dropout >= 1:
            raise ValueError("temperature and learning_rate must be positive, dropout below one")

    def as_dict(self):
        return asdict(self)
