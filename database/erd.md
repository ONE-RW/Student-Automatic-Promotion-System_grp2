```mermaid
erDiagram
  USERS ||--o{ MODULES : assigned_lecturer
  STUDENTS ||--o{ ENROLLMENTS : registers
  MODULES ||--o{ ENROLLMENTS : offers
  ENROLLMENTS ||--o| RESULTS : receives
  RESULTS ||--o{ REVIEWS : reviewed
  STUDENTS ||--o{ PREDICTIONS : scored
  USERS ||--o{ PREDICTIONS : initiates
  USERS ||--o{ REVIEWS : records
  USERS ||--o{ AUDIT_LOGS : performs
```

`deployment_schema.sql` defines the separate operational schema. The supplied LO2 schema is a read-only training source for the notebook and must never provide live accounts or marks.
