import secrets

from sqlalchemy import select

from .database import SessionLocal
from .main import _digest
from .models import Enrollment, Module, Student, User


def main():
    demo_accounts = {
        "registrar.demo": ("REGISTRAR", "Engineering"),
        "hod.demo": ("HOD", "Engineering"),
        "lecturer.demo": ("LECTURER", "Engineering"),
    }
    credentials = {}
    with SessionLocal() as db:
        for username, (role, department) in demo_accounts.items():
            if not db.scalar(select(User).where(User.username == username)):
                password = secrets.token_urlsafe(24)
                db.add(User(username=username, password_hash=_digest(password), role=role,
                            department=department, active=True))
                credentials[username] = password
        db.flush()
        student = db.scalar(select(Student).where(Student.student_number == "DEMO-2026-001"))
        if not student:
            student = Student(student_number="DEMO-2026-001", full_name="Demo Student",
                              programme="Information Technology", department="Engineering", level=6,
                              academic_year="2026/2027", semester_1_avg=71, semester_2_avg=74,
                              attendance=92, active=True)
            db.add(student)
            db.flush()
        student_user = db.scalar(select(User).where(User.username == "student.demo"))
        if not student_user:
            password = secrets.token_urlsafe(24)
            student_user = User(username="student.demo", password_hash=_digest(password), role="STUDENT",
                                department="Engineering", student_id=student.id, active=True)
            db.add(student_user)
            credentials["student.demo"] = password
        elif student_user.student_id is None:
            student_user.student_id = student.id
        lecturer = db.scalar(select(User).where(User.username == "lecturer.demo"))
        module = db.scalar(select(Module).where(Module.code == "DEMO101", Module.academic_year == "2026/2027"))
        if not module:
            module = Module(code="DEMO101", title="Demonstration Module", department="Engineering",
                            credits=12, level=6, academic_year="2026/2027", lecturer_user_id=lecturer.id,
                            compulsory=True)
            db.add(module)
            db.flush()
        if not db.scalar(select(Enrollment).where(Enrollment.student_id == student.id,
                                                   Enrollment.module_id == module.id)):
            db.add(Enrollment(student_id=student.id, module_id=module.id))
        db.commit()
    print("Demo accounts use synthetic data. Save these one-time credentials:")
    for username, password in credentials.items():
        print(f"{username}: {password}")
    if not credentials:
        print("All demo accounts already exist; no passwords were regenerated.")


if __name__ == "__main__":
    main()
