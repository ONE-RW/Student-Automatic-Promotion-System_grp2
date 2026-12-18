# Student Promotion System

Decision-support coursework project based on the supplied synthetic MySQL dataset and assignment brief.

## Project structure

- `frontend/`: React single-page application.
- `backend/`: Python API and deployment database models.
- `database/`: deployment schema and ERD source.
- `data/`: cleaning outputs and quality reports.
- `notebooks/`: reproducible model development notebook.
- `models/`: fitted pipeline and metadata (generated during model training).
- `tests/`: security and workflow tests.
- `reports/`: technical report and evidence.

## Important data and governance rules

The provided SQL is a training-only database script. Import it into MySQL as `student_promotion_lo2_lab`. The live application must use the separate `student_promotion_deployment` database described in `database/deployment_schema.sql`. Do not use dirty training rows as live marks or user accounts. Keep `promotion_decision` out of model inputs. Predictions are advisory; only the Registrar confirms and only the Administrator approves and publishes an outcome.

## Setup

1. Install XAMPP, Node.js, and Python 3.11+. Start XAMPP MySQL.
2. Create and activate a Python virtual environment, then run `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`, set database credentials and a strong session secret.
4. Apply `database/deployment_schema.sql` once in phpMyAdmin or with the MySQL CLI. This project initialized it during setup where XAMPP was available.
5. Create the first administrator with `python -m backend.create_admin`.
6. Start the API with `uvicorn backend.main:app --reload`.
7. In PowerShell, enter `frontend/` and run `npm.cmd install` followed by `npm.cmd run dev`. The `.cmd` form avoids PowerShell's script execution policy blocking `npm.ps1`.
8. Import the supplied SQL separately into the training database only when working on the notebook. It drops/recreates `student_promotion_lo2_lab`; inspect the script and back up any existing training schema before import.

## Run the notebook in VS Code

From the project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name student-promotion --display-name "Python (Student Promotion)"
code .
```

In VS Code, open `notebooks/student_promotion_pipeline.ipynb`, choose the `Python (Student Promotion)` kernel, then use **Run All** from the first cell downward. Confirm `.env` points to the imported `student_promotion_lo2_lab` training schema. Training compares four classifiers and may take a few minutes. It writes cleaned data, a quarantine CSV, and a quality report under `data/`, plus the fitted pipeline and metrics under `models/`. The notebook includes checks, plots, model scores, and five synthetic scoring examples; an example with missing mandatory marks is deliberately marked `NOT_SCORED`.

## Demo role accounts

After creating the initial admin, run `python -m backend.seed_demo_users` once to create synthetic Registrar, HoD, Lecturer, and Student accounts and a demo module/registration. The command prints one-time passwords; save them securely. There will be five accounts total if the initial admin exists. All dashboards use the same sign-in page and show role-appropriate navigation and records. Use the demo Lecturer dashboard to enter marks, submit them, and the HoD dashboard to forward or return them. The Student dashboard keeps marks private until a prediction is Registrar-confirmed and Administrator-published. Demo records are synthetic only.

The UI signs in against the API and renders records the current role can access. Use synthetic demonstration records only. Read `reports/README.md` for evidence requirements and limitations.
