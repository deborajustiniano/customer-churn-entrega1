from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


YesNo = Literal["Yes", "No"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
InternetOption = Literal["Yes", "No", "No internet service"]


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: Optional[float] = Field(ge=0)


class PredictionOutput(BaseModel):
    prediction: YesNo
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    risk_level: RiskLevel
    model_version: str
    request_id: UUID


class ModelMetadata(BaseModel):
    model_config = ConfigDict(strict=True)

    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    joblib_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class HealthOutput(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_name: str
    model_version: str
