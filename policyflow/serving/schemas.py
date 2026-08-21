from pydantic import BaseModel, Field


class ActRequest(BaseModel):
    """
    A flattened feature window matching TradingEnv's observation space:
    window_size * len(FEATURE_COLUMNS) values, followed by [position, unrealized_pnl].
    In production this would be built by a feature-serving component reading
    the same gold-layer store training reads from, to avoid train/serve skew.
    """

    features: list[float] = Field(
        ..., description="Flattened observation vector matching training obs_dim"
    )


class ActResponse(BaseModel):
    action: int = Field(..., description="0 = hold, 1 = buy, 2 = sell")
    action_name: str
    q_values: list[float]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
