import hashlib
import hmac
import json
import secrets
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from .config import MODEL_PATH, SESSION_SECRET
from .database import Base, engine, get_db
from .models import AuditLog, Enrollment, Module, Prediction, Result, Review, Student, User

app = FastAPI(title="Student Promotion Decision Support", version="1.0.0")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET, same_site="lax", https_only=False)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True,
                   allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"], allow_headers=["Content-Type", "X-CSRF-Token"])
ROLES = {"ADMIN", "REGISTRAR", "HOD", "LECTURER", "STUDENT"}


@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)


def audit(db: Session, actor: User | None, action: str, entity: str, entity_id: int | None, details: dict):
    db.add(AuditLog(actor_user_id=actor.id if actor else None, action=action, entity_type=entity,
                    entity_id=entity_id, details=json.dumps(details, default=str)))


def invalidate_predictions(db: Session, student_id: int, actor: User, reason: str):
    records = db.scalars(select(Prediction).where(
        Prediction.student_id == student_id,
        Prediction.status.in_(("CURRENT", "CONFIRMED")),
    )).all()
    for prediction in records:
        prediction.status = "STALE"
        audit(db, actor, "PREDICTION_MARKED_STALE", "prediction", prediction.id, {"reason": reason})


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(401, "Sign in is required")
    user = db.get(User, user_id)
    if not user or not user.active:
        request.session.clear()
        raise HTTPException(401, "Account is unavailable")
    return user


def require(*allowed):
    def dependency(user: User = Depends(current_user)):
        if user.role not in allowed:
            raise HTTPException(403, "Your role cannot perform this action")
        return user
    return dependency


def csrf(request: Request):
    token = request.headers.get("X-CSRF-Token")
    expected = request.session.get("csrf")
    if not token or not expected or not hmac.compare_digest(token, expected):
        raise HTTPException(403, "Invalid or missing CSRF token")


class LoginBody(BaseModel):
    username: str
    password: str


class StudentBody(BaseModel):
    student_number: str
    full_name: str
    programme: str
    department: str
    level: int = Field(ge=1, le=12)
    academic_year: str


class AcademicSummaryBody(BaseModel):
    semester_1_avg: float = Field(ge=0, le=100)
    semester_2_avg: float = Field(ge=0, le=100)
    attendance: float = Field(ge=0, le=100)


class ModuleBody(BaseModel):
    code: str
    title: str
    programme: str = "ALL"
    department: str
    credits: float = Field(gt=0)
    level: int = Field(ge=1, le=12)
    academic_year: str
    lecturer_user_id: int
    compulsory: bool = True


class MarkBody(BaseModel):
    cat_score: float = Field(ge=0, le=40)
    sa_score: float = Field(ge=0, le=60)


class ReviewBody(BaseModel):
    action: str
    reason: str = Field(min_length=4, max_length=2000)


class UserBody(BaseModel):
    username: str
    password: str = Field(min_length=6, max_length=128)
    role: str
    department: str | None = None
    student_id: int | None = None


class PasswordBody(BaseModel):
    password: str = Field(min_length=6, max_length=128)


class BatchPredictionBody(BaseModel):
    student_ids: list[int] = Field(min_length=1, max_length=200)


def _digest(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    value = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310000)
    return f"{salt.hex()}:{value.hex()}"


def _verify(password: str, stored: str) -> bool:
    try:
        salt_hex, hash_hex = stored.split(":", 1)
        return hmac.compare_digest(_digest(password, bytes.fromhex(salt_hex)), f"{salt_hex}:{hash_hex}")
    except (ValueError, TypeError):
        return False


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "student-promotion-api"}


@app.get("/api/auth/csrf")
def csrf_token(request: Request):
    request.session["csrf"] = secrets.token_urlsafe(32)
    return {"csrf_token": request.session["csrf"]}


@app.post("/api/auth/login")
def login(body: LoginBody, request: Request, response: Response, db: Session = Depends(get_db)):
    csrf(request)
    user = db.scalar(select(User).where(User.username == body.username.strip()))
    if not user or not user.active or not _verify(body.password, user.password_hash):
        raise HTTPException(401, "Invalid username or password")
    request.session.clear()
    request.session["user_id"] = user.id
    request.session["csrf"] = secrets.token_urlsafe(32)
    audit(db, user, "LOGIN", "user", user.id, {})
    db.commit()
    return {"id": user.id, "username": user.username, "role": user.role,
            "department": user.department, "csrf_token": request.session["csrf"]}


@app.post("/api/auth/logout")
def logout(request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    csrf(request)
    audit(db, user, "LOGOUT", "user", user.id, {})
    db.commit()
    request.session.clear()
    return {"status": "signed out"}


@app.get("/api/auth/me")
def me(user: User = Depends(current_user)):
    return {"id": user.id, "username": user.username, "role": user.role, "department": user.department}


@app.post("/api/admin/users", status_code=201)
def create_user(body: UserBody, request: Request, db: Session = Depends(get_db), admin: User = Depends(require("ADMIN"))):
    csrf(request)
    if body.role not in ROLES:
        raise HTTPException(422, "Unknown role")
    if body.role == "STUDENT":
        if not body.student_id or not db.get(Student, body.student_id):
            raise HTTPException(422, "Select an existing student record for a student account")
        if db.scalar(select(User).where(User.student_id == body.student_id)):
            raise HTTPException(409, "This student record already has a login account")
    elif body.student_id is not None:
        raise HTTPException(422, "Only student accounts can be linked to student records")
    if db.scalar(select(User).where(User.username == body.username.strip())):
        raise HTTPException(409, "Username already exists")
    user = User(username=body.username.strip(), password_hash=_digest(body.password), role=body.role,
                department=body.department, student_id=body.student_id)
    db.add(user)
    db.flush()
    audit(db, admin, "USER_CREATED", "user", user.id, {"role": user.role})
    db.commit()
    return {"id": user.id, "username": user.username, "role": user.role}


@app.get("/api/admin/users")
def list_users(db: Session = Depends(get_db), _: User = Depends(require("ADMIN"))):
    users = db.scalars(select(User).order_by(User.role, User.username)).all()
    return [{"id": user.id, "username": user.username, "role": user.role,
             "department": user.department, "active": user.active} for user in users]


@app.patch("/api/admin/users/{user_id}/active")
def set_user_active(user_id: int, active: bool, request: Request, db: Session = Depends(get_db), admin: User = Depends(require("ADMIN"))):
    csrf(request)
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404, "User account not found")
    if target.id == admin.id and not active:
        raise HTTPException(409, "You cannot deactivate your own signed-in account")
    target.active = active
    audit(db, admin, "USER_ACTIVATED" if active else "USER_DEACTIVATED", "user", target.id, {})
    db.commit()
    return {"id": target.id, "active": target.active}


@app.patch("/api/admin/users/{user_id}/password")
def change_user_password(user_id: int, body: PasswordBody, request: Request,
                         db: Session = Depends(get_db), admin: User = Depends(require("ADMIN"))):
    csrf(request)
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(404, "User account not found")
    target.password_hash = _digest(body.password)
    audit(db, admin, "USER_PASSWORD_CHANGED", "user", target.id, {})
    db.commit()
    return {"id": target.id, "status": "updated", "message": "Password updated successfully."}


@app.get("/api/departments")
def list_departments(db: Session = Depends(get_db), _: User = Depends(require("ADMIN"))):
    departments = set()
    for model in (User, Student, Module):
        departments.update(value for value in db.scalars(select(model.department)).all() if value and value.strip())
    return sorted(departments, key=str.casefold)


@app.get("/api/lecturers")
def list_lecturers(db: Session = Depends(get_db), actor: User = Depends(require("ADMIN", "HOD"))):
    query = select(User).where(User.role == "LECTURER", User.active.is_(True))
    if actor.role == "HOD":
        query = query.where(User.department == actor.department)
    return [{"id": lecturer.id, "username": lecturer.username, "department": lecturer.department}
            for lecturer in db.scalars(query.order_by(User.username)).all()]


@app.get("/api/admin/audit")
def audit_logs(db: Session = Depends(get_db), _: User = Depends(require("ADMIN"))):
    rows = db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(300)).all()
    return [{"id": x.id, "actor_user_id": x.actor_user_id, "action": x.action, "entity_type": x.entity_type,
             "entity_id": x.entity_id, "details": json.loads(x.details), "created_at": x.created_at} for x in rows]


@app.post("/api/students", status_code=201)
def create_student(body: StudentBody, request: Request, db: Session = Depends(get_db), _: User = Depends(require("ADMIN", "REGISTRAR"))):
    csrf(request)
    student = Student(**body.model_dump())
    db.add(student)
    db.flush()
    audit(db, _, "STUDENT_CREATED", "student", student.id, {})
    db.commit()
    return {"id": student.id, "student_number": student.student_number}


@app.get("/api/students")
def list_students(db: Session = Depends(get_db), actor: User = Depends(require("ADMIN", "REGISTRAR"))):
    query = select(Student).where(Student.active.is_(True))
    rows = db.scalars(query.order_by(Student.student_number)).all()
    return [{"id": row.id, "student_number": row.student_number, "full_name": row.full_name,
             "programme": row.programme, "department": row.department, "level": row.level,
             "academic_year": row.academic_year,
             "semester_1_avg": float(row.semester_1_avg) if row.semester_1_avg is not None else None,
             "semester_2_avg": float(row.semester_2_avg) if row.semester_2_avg is not None else None,
             "attendance": float(row.attendance) if row.attendance is not None else None} for row in rows]


@app.patch("/api/students/{student_id}/academic-summary")
def update_student_summary(student_id: int, body: AcademicSummaryBody, request: Request, db: Session = Depends(get_db), registrar: User = Depends(require("ADMIN", "REGISTRAR"))):
    csrf(request)
    student = db.get(Student, student_id)
    if not student:
        raise HTTPException(404, "Student not found")
    if registrar.role == "REGISTRAR" and registrar.department and registrar.department != student.department:
        raise HTTPException(403, "Student is outside your department")
    for key, value in body.model_dump().items():
        setattr(student, key, value)
    invalidate_predictions(db, student.id, registrar, "validated academic summary changed")
    audit(db, registrar, "ACADEMIC_SUMMARY_UPDATED", "student", student.id, body.model_dump())
    db.commit()
    return {"student_id": student.id, "summary_updated": True}


@app.post("/api/modules", status_code=201)
def create_module(body: ModuleBody, request: Request, db: Session = Depends(get_db), hod: User = Depends(require("HOD"))):
    csrf(request)
    lecturer = db.get(User, body.lecturer_user_id)
    if not lecturer or lecturer.role != "LECTURER" or lecturer.department != hod.department or body.department != hod.department:
        raise HTTPException(403, "Assign a lecturer in your department")
    module = Module(**body.model_dump())
    db.add(module)
    db.flush()
    if module.compulsory:
        affected_ids = db.scalars(select(Student.id).where(Student.department == module.department,
            Student.level == module.level, Student.academic_year == module.academic_year)).all()
        for student_id in affected_ids:
            invalidate_predictions(db, student_id, hod, "compulsory curriculum module changed")
    audit(db, hod, "MODULE_CREATED", "module", module.id, {"lecturer_id": lecturer.id})
    db.commit()
    return {"id": module.id, "code": module.code}


@app.get("/api/modules")
def modules(db: Session = Depends(get_db), user: User = Depends(current_user)):
    query = select(Module)
    if user.role == "LECTURER": query = query.where(Module.lecturer_user_id == user.id)
    if user.role in {"HOD", "STUDENT"}: query = query.where(Module.department == user.department)
    return [{"id": m.id, "code": m.code, "title": m.title, "programme": m.programme, "department": m.department, "credits": float(m.credits),
             "level": m.level, "academic_year": m.academic_year, "lecturer_user_id": m.lecturer_user_id,
             "compulsory": m.compulsory} for m in db.scalars(query.order_by(Module.code)).all()]


@app.post("/api/modules/{module_id}/register")
def register(module_id: int, request: Request, db: Session = Depends(get_db), student_user: User = Depends(require("STUDENT"))):
    csrf(request)
    student = db.get(Student, student_user.student_id) if student_user.student_id else None
    module = db.get(Module, module_id)
    if (not student or not module
            or (student.department, student.level, student.academic_year) != (module.department, module.level, module.academic_year)
            or module.programme not in {"ALL", student.programme}):
        raise HTTPException(422, "Student is not eligible for this module")
    if db.scalar(select(Enrollment).where(Enrollment.student_id == student.id, Enrollment.module_id == module.id)):
        raise HTTPException(409, "Already registered for this module")
    enrollment = Enrollment(student_id=student.id, module_id=module.id)
    db.add(enrollment)
    db.flush()
    invalidate_predictions(db, student.id, student_user, "module registration changed")
    audit(db, student_user, "MODULE_REGISTERED", "enrollment", enrollment.id, {"module_id": module.id})
    db.commit()
    return {"status": "registered", "enrollment_id": enrollment.id}


def enrollment_for(db: Session, enrollment_id: int, user: User, roles: tuple[str, ...]):
    row = db.execute(select(Enrollment, Module, Student, Result).join(Module, Enrollment.module_id == Module.id)
                     .join(Student, Enrollment.student_id == Student.id)
                     .outerjoin(Result, Result.enrollment_id == Enrollment.id)
                     .where(Enrollment.id == enrollment_id)).first()
    if not row:
        raise HTTPException(404, "Registration not found")
    enrollment, module, student, result = row
    if user.role not in roles: raise HTTPException(403, "Not allowed")
    if user.role == "LECTURER" and module.lecturer_user_id != user.id: raise HTTPException(403, "Module is not assigned to you")
    if user.role == "HOD" and module.department != user.department: raise HTTPException(403, "Outside your department")
    return enrollment, module, student, result


@app.get("/api/roster/{module_id}")
def roster(module_id: int, db: Session = Depends(get_db), user: User = Depends(require("LECTURER", "HOD", "REGISTRAR", "ADMIN"))):
    module = db.get(Module, module_id)
    if not module: raise HTTPException(404, "Module not found")
    if user.role == "LECTURER" and module.lecturer_user_id != user.id: raise HTTPException(403, "Module is not assigned to you")
    if user.role == "HOD" and module.department != user.department: raise HTTPException(403, "Outside your department")
    rows = db.execute(select(Enrollment, Student, Result).join(Student, Enrollment.student_id == Student.id)
                      .outerjoin(Result, Result.enrollment_id == Enrollment.id).where(Enrollment.module_id == module_id)).all()
    return [{"enrollment_id": e.id, "student_id": s.id, "student_number": s.student_number, "name": s.full_name,
             "cat": float(r.cat_score) if r and r.cat_score is not None else None,
             "sa": float(r.sa_score) if r and r.sa_score is not None else None,
             "final": float(r.cat_score + r.sa_score) if r and r.cat_score is not None and r.sa_score is not None else None,
             "status": r.status if r else "MISSING"} for e, s, r in rows]


@app.put("/api/enrollments/{enrollment_id}/marks")
def save_marks(enrollment_id: int, body: MarkBody, request: Request, db: Session = Depends(get_db), lecturer: User = Depends(require("LECTURER"))):
    csrf(request)
    enrollment, module, _, result = enrollment_for(db, enrollment_id, lecturer, ("LECTURER",))
    if result and result.status not in {"DRAFT", "RETURNED"}: raise HTTPException(409, "Submitted marks are locked until HoD returns them")
    if not result:
        result = Result(enrollment_id=enrollment.id, entered_by=lecturer.id)
        db.add(result)
    result.cat_score, result.sa_score, result.status = body.cat_score, body.sa_score, "DRAFT"
    db.flush()
    invalidate_predictions(db, enrollment.student_id, lecturer, "module marks changed")
    audit(db, lecturer, "MARKS_SAVED", "result", result.id, {"module": module.code})
    db.commit()
    return {"status": result.status, "final_score": body.cat_score + body.sa_score}


@app.post("/api/enrollments/{enrollment_id}/submit")
def submit_marks(enrollment_id: int, request: Request, db: Session = Depends(get_db), lecturer: User = Depends(require("LECTURER"))):
    csrf(request)
    enrollment, module, _, result = enrollment_for(db, enrollment_id, lecturer, ("LECTURER",))
    if not result or result.cat_score is None or result.sa_score is None: raise HTTPException(422, "Complete valid marks before submitting")
    if result.status not in {"DRAFT", "RETURNED"}: raise HTTPException(409, "Marks are already submitted")
    result.status = "SUBMITTED"
    audit(db, lecturer, "MARKS_SUBMITTED", "result", result.id, {"module": module.code})
    db.commit()
    return {"status": result.status}


@app.post("/api/enrollments/{enrollment_id}/hod-review")
def hod_review(enrollment_id: int, body: ReviewBody, request: Request, db: Session = Depends(get_db), hod: User = Depends(require("HOD"))):
    csrf(request)
    enrollment, module, _, result = enrollment_for(db, enrollment_id, hod, ("HOD",))
    if not result or result.status != "SUBMITTED": raise HTTPException(409, "Only submitted marks can be reviewed")
    if body.action not in {"FORWARD", "RETURN"}: raise HTTPException(422, "Use FORWARD or RETURN")
    result.status = "FORWARDED" if body.action == "FORWARD" else "RETURNED"
    db.add(Review(result_id=result.id, actor_user_id=hod.id, stage="HOD", action=body.action, reason=body.reason))
    audit(db, hod, f"HOD_{body.action}", "result", result.id, {"module": module.code, "student_id": enrollment.student_id})
    db.commit()
    return {"status": result.status}


def complete_student_record(db: Session, student: Student):
    # These summary fields are optional at scoring time: the trained pipeline
    # has a fitted median imputer and records a warning when it must use it.
    missing = []
    enrolled_modules = db.scalars(select(Module).join(Enrollment, Enrollment.module_id == Module.id)
                                  .where(Enrollment.student_id == student.id)).all()
    compulsory = db.scalars(select(Module).where(Module.department == student.department, Module.level == student.level,
        Module.academic_year == student.academic_year, Module.compulsory.is_(True),
        Module.programme.in_(("ALL", student.programme)))).all()
    registered = {m.id for m in enrolled_modules}
    if any(m.id not in registered for m in compulsory): missing.append("compulsory module registrations")
    compulsory_enrollment_ids = db.scalars(select(Enrollment.id).join(Module, Module.id == Enrollment.module_id)
        .where(Enrollment.student_id == student.id, Module.compulsory.is_(True),
               Module.programme.in_(("ALL", student.programme)))).all()
    results = db.execute(select(Result, Module).join(Enrollment, Enrollment.id == Result.enrollment_id)
                         .join(Module, Module.id == Enrollment.module_id).where(Enrollment.student_id == student.id)).all()
    relevant = [r for r, m in results if m.compulsory and m.programme in {"ALL", student.programme}]
    result_enrollment_ids = {r.enrollment_id for r, m in results if m.compulsory and m.programme in {"ALL", student.programme}}
    if (not compulsory_enrollment_ids or not relevant or result_enrollment_ids != set(compulsory_enrollment_ids)
            or any(r.status != "FORWARDED" or r.cat_score is None or r.sa_score is None for r in relevant)):
        missing.append("complete HoD-forwarded marks for compulsory modules")
    if any(float(r.cat_score) < 0 or float(r.cat_score) > 40 or float(r.sa_score) < 0 or float(r.sa_score) > 60 for r in relevant if r.cat_score is not None and r.sa_score is not None):
        missing.append("valid CAT/SA marks")
    if missing: raise HTTPException(422, {"status": "NOT_SCORED", "reason": "; ".join(dict.fromkeys(missing))})
    mark_values = [float(r.cat_score + r.sa_score) for r in relevant]
    registered_modules = len(enrolled_modules)
    registered_credits = sum(float(m.credits) for m in enrolled_modules)
    passed_modules = sum(v >= 50 for v in mark_values)
    earned_credits = sum(float(m.credits) for r, m in results
                         if m.compulsory and float(r.cat_score + r.sa_score) >= 50)
    if registered_modules == 0 or registered_credits <= 0:
        raise HTTPException(422, {"status": "NOT_SCORED", "reason": "positive module registrations and credits are required"})
    semester_1_avg = float(student.semester_1_avg) if student.semester_1_avg is not None else None
    semester_2_avg = float(student.semester_2_avg) if student.semester_2_avg is not None else None
    annual_avg = (semester_1_avg + semester_2_avg) / 2 if semester_1_avg is not None and semester_2_avg is not None else None
    return {"level": student.level, "semester_1_avg": semester_1_avg,
            "semester_2_avg": semester_2_avg, "annual_avg": annual_avg,
            "registered_modules": registered_modules, "passed_modules": passed_modules,
            "failed_modules": sum(v < 50 for v in mark_values), "registered_credits": sum(float(m.credits) for m in enrolled_modules),
            "earned_credits": earned_credits,
            "attendance": float(student.attendance) if student.attendance is not None else None,
            "core_modules_failed": sum(v < 50 for v in mark_values),
            "reassessment_modules": sum(v < 50 for v in mark_values), "previous_repeats": 0,
            "pass_rate": passed_modules / registered_modules,
            "credit_completion_rate": earned_credits / registered_credits,
            "semester_change": semester_2_avg - semester_1_avg if semester_1_avg is not None and semester_2_avg is not None else None,
            "programme": student.programme}


def prediction_warnings(features: dict):
    labels = {"semester_1_avg": "Semester 1 average", "semester_2_avg": "Semester 2 average",
              "attendance": "Attendance"}
    missing = [label for field, label in labels.items() if features.get(field) is None]
    return ["Model imputation was used for missing: " + ", ".join(missing) + "."] if missing else []


def predict_features(pipeline, features: dict):
    expected = list(getattr(pipeline, "feature_names_in_", []))
    if not expected:
        raise ValueError("Saved pipeline does not include its expected feature schema")
    # Derive training-time features here as well, so single and batch scoring
    # remain compatible if an input builder only supplies the raw academic fields.
    features = dict(features)
    if "pass_rate" in expected and "pass_rate" not in features:
        count = float(features.get("registered_modules") or 0)
        features["pass_rate"] = float(features.get("passed_modules") or 0) / count if count else 0.0
    if "credit_completion_rate" in expected and "credit_completion_rate" not in features:
        credits = float(features.get("registered_credits") or 0)
        features["credit_completion_rate"] = float(features.get("earned_credits") or 0) / credits if credits else 0.0
    if "semester_change" in expected and "semester_change" not in features:
        if "semester_1_avg" in features and "semester_2_avg" in features:
            features["semester_change"] = float(features["semester_2_avg"]) - float(features["semester_1_avg"])
    missing = [column for column in expected if column not in features]
    if missing:
        raise ValueError(f"Prediction input is missing model features: {', '.join(missing)}")
    frame = pd.DataFrame([[features[column] for column in expected]], columns=expected)
    if frame.shape != (1, len(expected)):
        raise ValueError("Prediction input does not match the saved feature schema")
    prediction = str(pipeline.predict(frame)[0])
    probabilities = pipeline.predict_proba(frame)[0]
    scores = {str(label): float(score) for label, score in zip(pipeline.classes_, probabilities)}
    return prediction, scores


@app.post("/api/predictions/{student_id}")
def run_prediction(student_id: int, request: Request, db: Session = Depends(get_db), actor: User = Depends(require("REGISTRAR", "ADMIN"))):
    csrf(request)
    student = db.get(Student, student_id)
    if not student: raise HTTPException(404, "Student not found")
    if actor.role == "ADMIN" and actor.department and actor.department != student.department: raise HTTPException(403, "Outside your department")
    features = complete_student_record(db, student)
    if not MODEL_PATH.is_file(): raise HTTPException(503, "Trained model is unavailable; train/export the model before scoring")
    try:
        pipeline = joblib.load(MODEL_PATH)
        prediction, scores = predict_features(pipeline, features)
    except Exception as exc:
        raise HTTPException(503, f"Model artifact or feature schema is invalid: {exc}") from exc
    snapshot = json.dumps(features, sort_keys=True)
    warnings = prediction_warnings(features)
    record = Prediction(student_id=student.id, input_hash=hashlib.sha256(snapshot.encode()).hexdigest(),
                        model_version=str(getattr(pipeline, "model_version", "trained-pipeline")), outcome=prediction,
                        scores=json.dumps(scores), status="CURRENT", created_by=actor.id)
    db.add(record)
    db.flush()
    audit(db, actor, "PREDICTION_CREATED", "prediction", record.id,
          {"student_id": student.id, "model_output_advisory": True, "data_quality_warnings": warnings})
    db.commit()
    return {"id": record.id, "outcome": prediction, "scores": scores, "status": "CURRENT",
            "warnings": warnings,
            "message": ("Prediction created. " + " ".join(warnings) if warnings else
                        "Prediction created; registrar verification is required before it becomes an academic decision.")}


@app.post("/api/predictions/batch/run")
def run_batch_predictions(body: BatchPredictionBody, request: Request, db: Session = Depends(get_db), actor: User = Depends(require("REGISTRAR", "ADMIN"))):
    csrf(request)
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Trained model is unavailable; train/export the model before scoring")
    try:
        pipeline = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise HTTPException(503, f"Model artifact is invalid: {exc}") from exc
    results = []
    for student_id in dict.fromkeys(body.student_ids):
        student = db.get(Student, student_id)
        if not student:
            results.append({"student_id": student_id, "status": "NOT_SCORED", "reason": "Student not found"})
            continue
        if actor.role == "ADMIN" and actor.department and actor.department != student.department:
            results.append({"student_id": student_id, "status": "NOT_SCORED", "reason": "Outside your department"})
            continue
        try:
            features = complete_student_record(db, student)
            predicted, scores = predict_features(pipeline, features)
        except HTTPException as exc:
            detail = exc.detail.get("reason", str(exc.detail)) if isinstance(exc.detail, dict) else str(exc.detail)
            results.append({"student_id": student_id, "status": "NOT_SCORED", "reason": detail})
            continue
        warnings = prediction_warnings(features)
        snapshot = json.dumps(features, sort_keys=True)
        prediction = Prediction(student_id=student.id, input_hash=hashlib.sha256(snapshot.encode()).hexdigest(),
            model_version=str(getattr(pipeline, "model_version", "trained-pipeline")), outcome=predicted,
            scores=json.dumps(scores), status="CURRENT", created_by=actor.id)
        db.add(prediction)
        db.flush()
        audit(db, actor, "BATCH_PREDICTION_CREATED", "prediction", prediction.id,
              {"student_id": student.id, "model_output_advisory": True, "data_quality_warnings": warnings})
        results.append({"student_id": student.id, "prediction_id": prediction.id, "status": "SCORED",
                        "outcome": predicted, "scores": scores, "warnings": warnings})
    db.commit()
    return {"results": results, "scored": sum(row["status"] == "SCORED" for row in results),
            "not_scored": sum(row["status"] == "NOT_SCORED" for row in results),
            "imputed": sum(bool(row.get("warnings")) for row in results if row["status"] == "SCORED")}


@app.post("/api/predictions/{prediction_id}/registrar-review")
def registrar_review(prediction_id: int, body: ReviewBody, request: Request, db: Session = Depends(get_db), registrar: User = Depends(require("REGISTRAR"))):
    csrf(request)
    prediction = db.get(Prediction, prediction_id)
    if not prediction or prediction.status != "CURRENT": raise HTTPException(404, "Current prediction not found")
    if body.action not in {"CONFIRM", "RETURN"}: raise HTTPException(422, "Use CONFIRM or RETURN")
    prediction.status = "CONFIRMED" if body.action == "CONFIRM" else "RETURNED"
    result_ids = db.scalars(select(Result.id).join(Enrollment, Result.enrollment_id == Enrollment.id)
                            .where(Enrollment.student_id == prediction.student_id, Result.status == "FORWARDED")).all()
    for result_id in result_ids:
        db.add(Review(result_id=result_id, actor_user_id=registrar.id, stage="REGISTRAR", action=body.action, reason=body.reason))
    audit(db, registrar, f"PREDICTION_{body.action}", "prediction", prediction.id, {"reason": body.reason})
    db.commit()
    return {"status": prediction.status}


@app.post("/api/predictions/{prediction_id}/approve")
def approve_prediction(prediction_id: int, body: ReviewBody, request: Request, db: Session = Depends(get_db), admin: User = Depends(require("ADMIN"))):
    csrf(request)
    prediction = db.get(Prediction, prediction_id)
    if not prediction or prediction.status != "CONFIRMED": raise HTTPException(409, "Only Registrar-confirmed predictions can be approved")
    if body.action != "APPROVE": raise HTTPException(422, "Use APPROVE")
    prediction.status = "PUBLISHED"
    db.add(Review(result_id=db.scalar(select(Result.id).join(Enrollment, Enrollment.id == Result.enrollment_id)
                                       .where(Enrollment.student_id == prediction.student_id).limit(1)),
                  actor_user_id=admin.id, stage="ADMIN", action="PUBLISH", reason=body.reason))
    audit(db, admin, "PREDICTION_PUBLISHED", "prediction", prediction.id, {"official_outcome": prediction.outcome, "reason": body.reason})
    db.commit()
    return {"status": "PUBLISHED", "official_outcome": prediction.outcome}


@app.get("/api/student/portal")
def student_portal(db: Session = Depends(get_db), user: User = Depends(require("STUDENT"))):
    student = db.get(Student, user.student_id) if user.student_id else None
    if not student: raise HTTPException(404, "Student profile is not linked")
    published = db.scalar(select(Prediction).where(Prediction.student_id == student.id, Prediction.status == "PUBLISHED")
                          .order_by(Prediction.created_at.desc()).limit(1))
    eligible_modules = db.scalars(select(Module).where(Module.department == student.department,
        Module.level == student.level, Module.academic_year == student.academic_year,
        Module.programme.in_(("ALL", student.programme)))).all()
    registered_module_ids = db.scalars(select(Enrollment.module_id).where(Enrollment.student_id == student.id)).all()
    module_data = [{"id": m.id, "code": m.code, "title": m.title, "programme": m.programme, "department": m.department,
                    "credits": float(m.credits), "level": m.level, "academic_year": m.academic_year}
                   for m in eligible_modules]
    rows = db.execute(select(Module, Result).join(Enrollment, Enrollment.module_id == Module.id)
                      .outerjoin(Result, Result.enrollment_id == Enrollment.id)
                      .where(Enrollment.student_id == student.id).order_by(Module.code)).all()
    return {"published": published is not None,
            "message": "Marks are visible as they move through review. The official decision appears after publication." if not published else None,
            "promotion_status": published.outcome if published else None, "modules": module_data,
            "registered_module_ids": registered_module_ids,
            "marks": [{"module": m.code, "title": m.title,
                       "cat": float(r.cat_score) if r and r.cat_score is not None else None,
                       "sa": float(r.sa_score) if r and r.sa_score is not None else None,
                       "final": float(r.cat_score + r.sa_score) if r and r.cat_score is not None and r.sa_score is not None else None,
                       "workflow_status": r.status if r else "NOT ENTERED"} for m, r in rows]}


@app.get("/api/dashboard")
def dashboard(db: Session = Depends(get_db), user: User = Depends(current_user)):
    if user.role == "STUDENT": return student_portal(db, user)
    modules_list = db.scalars(select(Module) if user.role != "LECTURER" else select(Module).where(Module.lecturer_user_id == user.id)).all()
    module_ids = [m.id for m in modules_list]
    query = select(Enrollment, Student, Result).join(Student, Enrollment.student_id == Student.id).outerjoin(Result, Result.enrollment_id == Enrollment.id)
    if user.role == "LECTURER": query = query.where(Enrollment.module_id.in_(module_ids))
    if user.role == "HOD": query = query.where(Student.department == user.department)
    rows = db.execute(query.limit(500)).all()
    prediction_query = select(Prediction).order_by(Prediction.created_at.desc()).limit(300)
    if user.role == "REGISTRAR": prediction_query = prediction_query.where(Prediction.status.in_(("CURRENT", "CONFIRMED", "RETURNED", "PUBLISHED")))
    if user.role == "HOD": prediction_query = select(Prediction).where(Prediction.student_id.in_(
        select(Student.id).where(Student.department == user.department))).order_by(Prediction.created_at.desc()).limit(300)
    predictions = db.scalars(prediction_query).all()
    return {"role": user.role, "modules": [{"id": m.id, "code": m.code, "title": m.title, "department": m.department} for m in modules_list],
            "records": [{"enrollment_id": e.id, "student_id": s.id, "student_number": s.student_number, "name": s.full_name,
                         "module_id": e.module_id, "module_code": next((m.code for m in modules_list if m.id == e.module_id), str(e.module_id)),
                         "module_title": next((m.title for m in modules_list if m.id == e.module_id), "Module"),
                         "status": r.status if r else "MISSING",
                         "cat": float(r.cat_score) if r and r.cat_score is not None else None,
                         "sa": float(r.sa_score) if r and r.sa_score is not None else None,
                         "final": float(r.cat_score + r.sa_score) if r and r.cat_score is not None and r.sa_score is not None else None} for e,s,r in rows],
            "predictions": [{"id": p.id, "student_id": p.student_id, "outcome": p.outcome,
                             "scores": json.loads(p.scores), "status": p.status, "created_at": p.created_at}
                            for p in predictions]}
