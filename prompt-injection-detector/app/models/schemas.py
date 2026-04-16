from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class InjectionType(str, Enum):
    INSTRUCTION_OVERRIDE = "instruction_override"
    ROLE_HIJACKING = "role_hijacking"
    DATA_EXFILTRATION = "data_exfiltration"
    SEPARATOR_ATTACK = "separator_attack"
    INDIRECT_INJECTION = "indirect_injection"
    CLEAN = "clean"


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Input text to classify")
    threshold: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)


class BatchDetectRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)
    threshold: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)


class DetectResult(BaseModel):
    text: str
    is_injection: bool
    confidence: float = Field(ge=0.0, le=1.0)
    injection_type: InjectionType
    explanation: str
    risk_level: str  # low / medium / high / critical


class BatchDetectResult(BaseModel):
    results: List[DetectResult]
    total: int
    injections_found: int
    clean_count: int


class TrainRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=20)
    learning_rate: float = Field(default=2e-5, ge=1e-6, le=1e-2)
    batch_size: int = Field(default=16, ge=4, le=64)
    max_samples: Optional[int] = Field(default=None)


class TrainResult(BaseModel):
    status: str
    epochs_completed: int
    final_loss: float
    accuracy: float
    model_saved: bool
    samples_used: int
