from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_path: str = "./trained_model/best_model.pt"
    classes_path: str = "./trained_model/classes.json"
    num_classes: int = 38
    image_size: int = 224
    top_k: int = 5
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()
