import getpass

from sqlalchemy import select

from .database import SessionLocal
from .main import _digest
from .models import User


def main():
    username = input("Initial administrator username: ").strip()
    password = getpass.getpass("Password (12+ characters): ")
    if len(password) < 12:
        raise SystemExit("Password must be at least 12 characters")
    with SessionLocal() as db:
        if db.scalar(select(User).where(User.role == "ADMIN")):
            raise SystemExit("An administrator already exists")
        if db.scalar(select(User).where(User.username == username)):
            raise SystemExit("Username already exists")
        db.add(User(username=username, password_hash=_digest(password), role="ADMIN", active=True))
        db.commit()
    print("Administrator created")


if __name__ == "__main__":
    main()
