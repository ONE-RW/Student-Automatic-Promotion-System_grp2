import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEPLOYMENT_DATABASE_URL = os.getenv(
    "DEPLOYMENT_DATABASE_URL",
    "mysql+pymysql://root:@127.0.0.1/student_promotion_deployment?charset=utf8mb4",
)
TRAINING_DATABASE_URL = os.getenv(
    "TRAINING_DATABASE_URL",
    "mysql+pymysql://root:@127.0.0.1/student_promotion_lo2_lab?charset=utf8mb4",
)
SESSION_SECRET = os.getenv("SESSION_SECRET", "local-development-change-this-secret")
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "promotion_pipeline.joblib"))
