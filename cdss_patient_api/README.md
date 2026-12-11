# HEARTLINK C Backend 개발 안내

가상 환자·입원 조회, S5 예측 연동, 퇴원 안내문 생성과 검토를 담당하는 FastAPI입니다. 안내문 수정의 현재 상태와 Frontend 연동 계약은 [2026-12-04 인계](#2026-12-04-인계--퇴원-안내문-수정-api)를 참고합니다.

## 1. 폴더 열기

ZIP을 풀고 `cdss_patient_api` 폴더를 VS Code에서 엽니다. 터미널의 현재 위치에 `requirements.txt`가 보여야 합니다. Python 3.11 또는 3.12 환경을 권장합니다.

## 2. 설치

Windows PowerShell에서는 활성화 없이 다음 명령을 순서대로 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS/Linux에서는 다음 명령을 사용합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 3. DB 연결 설정

`.env.example`을 복사해 `.env`라는 이름으로 저장합니다. 파일명이 `.env.txt`가 아닌지 확인하세요.

DBeaver의 같은 연결에서 확인한 정보를 `.env`에 입력합니다.

| .env 항목 | DBeaver에서 확인할 내용 |
|---|---|
| PGHOST | 호스트/서버 주소 |
| PGPORT | 포트. 보통 5432지만 실제 설정 사용 |
| PGDATABASE | `cdss_demo`를 만든 **데이터베이스 이름** |
| PGUSER | 사용자명 |
| PGPASSWORD | 비밀번호 |
| PGSSLMODE | DB의 실제 SSL 접속 설정에 맞게 조정 |

`PGDATABASE`는 스키마 이름인 `cdss_demo`가 아닙니다. DBeaver가 연결된 데이터베이스 이름을 적습니다.

DB가 다른 호스트에 있으면 Backend에서 접근 가능한 DB 주소를 사용합니다. 포트 전달이 필요한 환경은 승인된 연결을 준비한 뒤 전달된 주소와 포트를 설정합니다.

실제 비밀번호는 `.env`에만 입력하고 저장소에는 올리지 않습니다. 터미널에서 기존 PG 환경변수를 설정했다면 해당 환경변수가 `.env`보다 우선합니다.

## 4. API 실행

Windows:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

macOS/Linux:

```bash
.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

실행한 터미널은 켜둡니다. 코드 수정이나 종료를 위해서는 `Ctrl+C`를 누릅니다.

같은 컴퓨터의 브라우저에서 `http://127.0.0.1:8000/docs`를 열면 API 테스트 화면이 나옵니다.

### S5 가상 환자 시연

시연은 가상 환자 D001~D010만 대상으로 합니다. API와 Mock은 모두 로컬 주소에 바인딩합니다. DB 접속 설정이 저장된 `.env`를 사용해 이 폴더에서 실행합니다.

```powershell
# 창 1 · 기존 Mock 서버
python mock_prediction_server.py

# 창 2 · 환자 API. 기존 8000과 함께 실행할 경우 8001을 사용합니다.
$env:HEARTLINK_S5_DEMO = '1'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --env-file .env
```

`cdss_frontend` 폴더의 별도 창에서 `$env:VITE_HEARTLINK_API_URL = 'http://127.0.0.1:8001'`을 설정하고 `npm run dev -- --host 127.0.0.1 --port 5173 --strictPort`를 실행합니다.

시연 모드는 승인된 예정 시각에서 48시간을 빼고 ECG·Echo 적격 여부를 판단합니다. 30% 분류 기준과 `MOCK_UI_TEST_NOT_CLINICAL` 응답은 테스트에 사용합니다. 실제 S5 API 연동에는 A의 요청·응답 명세와 추출 코드 확인이 필요합니다.

D001~D010의 실제 S5 결과를 확인할 때는 별도 환자 API에 `HEARTLINK_S5_DEMO=0`, `HEARTLINK_PREDICTION_API_URL`에 A의 URL, `HEARTLINK_S5_LIVE_REQUEST_FILE`에 10명 ID 매핑과 요청이 담긴 JSON의 절대 경로를 지정합니다. 대시보드에서 `VITE_HEARTLINK_API_URL`은 이 환자 API의 로컬 주소로, `VITE_HEARTLINK_S5_LIVE`는 `1`로 설정합니다. **가상 환자 10명**에서 환자를 선택하면 DB 시각·임상값을 검증한 다음 A의 `/predict`를 호출합니다. 집중관리군은 확률을 먼저 표시한 뒤 `/predict-with-explanation`에서 받은 실제 증가 기여요인을 표시합니다.

### B 교육 API 연결

환자 화면에서 AI 초안을 생성하면 C Backend가 선택한 환자와 입원의 데이터를 확인하고 B의 `POST /patient-education`을 호출합니다. C2 경로는 저장된 C2 평가 결과와 가상 환자 카탈로그를 사용합니다. 생성 응답 대기 제한은 600초이며, 결과는 의료진 검토용 초안으로 표시됩니다.

C Backend 프로세스 환경이나 로컬 `.env`에 `HEARTLINK_EDUCATION_API_URL`을 설정합니다. 예시 값은 `https://education-api.example.com`이며, 실행할 때는 해당 환경에서 접근 가능한 B의 기본 URL을 사용합니다. 주소가 없으면 B 호출이 필요한 요청에 HTTP 503을 반환합니다.

인증이 필요한 C2 초안 생성과 서명된 안내문 수정에는 기존 `HEARTLINK_C_BACKEND_TOKEN`을 C Backend 환경에 설정합니다. 토큰을 전송하는 경우 호스트가 다르면 HTTPS를 사용합니다.

## 5. 순서대로 확인

| 순서 | 요청 | 기대 결과 |
|---|---|---|
| 1 | GET /health | API 프로세스 `ok` (아직 DB 확인 아님) |
| 2 | GET /health/db | DB와 두 테이블을 조회할 수 있으면 `connected` |
| 3 | GET /patients?subject_id=DEMO-001 | 가상환자 A의 기본정보 1건 |
| 4 | GET /patients/DEMO-001 | 기본정보 + 현재 입원의 입원일·예정일 |
| 5 | GET /patients?subject_id=DEMO-999 | `items: []`, `total: 0` |
| 6 | GET /patients/DEMO-999 | HTTP 404 |

검색 API는 정확한 ID 일치 검색입니다. 현재 입원(`dischtime IS NULL`)이 있는 환자만 검색 결과에 포함합니다.

환자 상세 API는 저장된 환자 자체는 조회할 수 있으며, 현재 입원이 없으면 `current_admissions`가 빈 목록입니다. 현재 입원이 여러 건이면 모두 반환하므로 프론트엔드에서 입원을 선택해야 합니다.

### 검색 결과 예시

```json
{
  "items": [
    {"subject_id": "DEMO-001", "patient_name": "가상환자 A", "gender": "M", "age": 72}
  ],
  "total": 1
}
```

### 환자 선택 후 상세 결과 예시

```json
{
  "subject_id": "DEMO-001",
  "patient_name": "가상환자 A",
  "gender": "M",
  "age": 72,
  "current_admissions": [
    {"hadm_id": "ADM-001", "admittime": "2026-11-04T10:00:00", "expected_discharge": null}
  ]
}
```

날짜는 ISO 형식, 결측 예정일은 JSON `null`입니다. 성별 M/F/U는 화면에서 남성/여성/미상으로 바꿔 표시합니다. 입원 ID는 화면에서 숨기더라도 다음 API 요청·저장에 사용합니다.

### 과거력과 과거 입원력

변경 전 PostgreSQL 16의 `pg_dump -Fc`로 대상 DB를 백업한 뒤 `sql/add_clinical_history.sql`을 적용합니다. D001–D013의 가상 시연 자료를 적재할 때만 `sql/seed_demo_clinical_history.sql`을 이어서 실행합니다. 이 시드는 기존 가상 환자의 현재 입원과 원본 건수를 확인한 뒤 과거 입원과 중환자실 일시를 복원합니다. 모델의 양성 플래그를 참고한 합성 과거력과 별도의 입원 진단 시나리오를 출처와 함께 추가합니다. 근거가 없는 진단일과 코드는 비워 둡니다.

`GET /patients/{subject_id}/admissions/{hadm_id}/clinical-history`는 시간대가 포함된 `prediction_time`을 선택적으로 받습니다. 현재 입원 시작과 저장된 예측 시점 중 이른 시점까지 퇴원한 입원을 집계합니다. 저장 예측이 없으면 현재 입원 시작을 기준으로 사용합니다. 최근 30·90·365일은 해당 기준에서 퇴원일로 계산하며 질환별 집계에는 주진단을 사용합니다. 환자별 이력 확인 시점이 기록되어 있고 해당 기록이 없으면 `no_records`, 확인 시점과 기록이 모두 없으면 `unknown`을 반환합니다. `unknown`인 입원력의 집계는 `null`입니다.

Frontend에서 Vite 프록시를 사용하려면 Vite 실행 환경에 `VITE_HEARTLINK_API_URL=/heartlink-api`와 `HEARTLINK_LOCAL_PROXY_TARGET`을 설정합니다. 예를 들어 Backend를 이 문서의 로컬 실행 명령으로 시작했다면 프록시 대상은 `http://127.0.0.1:8000`입니다.

## 파일 구조

- `app/main.py`: API 경로, 요청·응답 형식, 개발용 CORS 설정
- `app/database.py`: PostgreSQL 조회·저장 연결과 오류 처리
- `.env.example`: DB 연결 설정 양식
- `requirements.txt`: 실행 의존성
- `sql/create_demo_patients.sql`: 앞서 제공한 가상 데이터 생성 SQL 사본. 이미 실행했다면 재실행 불필요
- `tests/test_api.py`: DB 대역을 사용한 API 계약·오류 처리 테스트
- `tests/verify_discharge_guides.py`: 안내문 생성·직접 수정·확정·이력의 기존 통합 검증

## 테스트

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

macOS/Linux에서는 위 명령의 파이썬 경로를 `.venv/bin/python`으로 바꿉니다.

테스트의 DB 대역은 실제 PostgreSQL 통합 검증을 대신하지 않습니다. 사용자 DB 연결은 위 `/health/db`, 검색, 상세 요청으로 확인해야 합니다.

## 2026-12-04 인계 — 퇴원 안내문 수정 API

C Backend는 안내문 수정 후보 생성·조회·반영·취소 API를 제공합니다. 동작 기준은 B가 전달한 `EDUCATION_REVISION_API_FINAL.md`입니다. 이번 인계의 수정 기능은 가상 환자 시연 범위이며, 의료진 식별값은 시연용 입력입니다. 환자 제공은 차단된 상태입니다.

### 구현 흐름

1. 최초 생성에서는 B에 보낸 `generation_request`를 보존합니다. B가 서명 상태를 발급하면 첫 안내문 버전과 같은 트랜잭션으로 저장합니다. C가 안내문 ID를 발급하기 전에 받은 초기 상태는 최초 `state_id` 하나를 안내문 하나에 연결합니다.
2. 수정 요청이 오면 C가 DB에서 기준 버전과 생성 요청·서명 상태를 읽고, B가 서명한 `edit_map`에서 해당 문장 좌표의 수정 가능 여부를 확인합니다. 최초 상태가 `unbound`이면 C가 DB에서 읽은 초기 상태 ID로 B 연결 헤더를 구성합니다.
3. B가 수락하면 C는 후보의 버전·검증 범위·환자와 입원 식별값·확정 임상정보를 확인합니다. 일반 안내문 이력과 분리해 후보 및 서명 상태를 서버 내부에 저장합니다. 같은 C 기준 버전의 대기 후보는 한 건으로 제한됩니다.
4. 의료진이 후보를 반영할 때 C가 기준 버전을 다시 확인합니다. **새 안내문 버전, 해당 B 상태, 후보의 반영 기록**을 한 트랜잭션에서 저장합니다. 새 버전은 `pending_review`이며, 이전 승인 이력은 이전 버전에 남습니다. 취소하면 후보만 `cancelled`로 바뀝니다. B 거절 시 기존 안내문이 유지됩니다.

**C 이력 번호와 B 수정 번호를 각각 사용합니다.** C의 확정은 C 이력 번호만 올립니다. 예를 들어 C v2 / B v2를 확정하면 C v3 / B v2가 되며, 다음 B 수정 후보는 B v3입니다. 반영 API에는 C에서 읽은 버전 번호를 전달합니다.

AI 수정의 검증 범위는 `rules_semantic_objectives`입니다. 직접 수정은 `rules_only`이며 `pending_manual_components`에 수동 검토가 필요한 항목이 표시됩니다. B가 지정한 모듈의 의미 검증 미실행은 의료진 검토 권고로 표시합니다. 규칙 실패, 안전성 문제, 필수 교육 검증과 다른 모듈의 제한은 기존 차단 조건을 따릅니다.

### 변경 파일과 DB

| 파일 | 역할 |
| --- | --- |
| [app/patient_education.py](app/patient_education.py) | B 공통 연결·인증, 최초 생성 상태 분리, AI·직접 수정 요청 및 응답 검증, 후보 API 네 개 |
| [app/discharge_guides.py](app/discharge_guides.py) | C/B 기준 버전 조회, 서명된 좌표 확인, 후보 보관·반영·취소, 버전 충돌 방지, 기존 직접 수정 전환 |
| [app/education_review.py](app/education_review.py) | AI·직접 수정본의 최종 검토 조건과 권고 처리. 퇴원 처방 미확정과 수분 지침이 있으나 하루 제한량이 비어 있는 경우는 검토 권고로 표시 |
| [sql/add_discharge_guide_revision_states.sql](sql/add_discharge_guide_revision_states.sql) | 버전별 B 서명 상태 저장 테이블과 최초 상태 ID 중복 방지 |
| [sql/add_discharge_guide_revision_candidates.sql](sql/add_discharge_guide_revision_candidates.sql) | 서버 내부 후보 테이블, 동일 기준 버전의 대기 후보 고유 인덱스, 앱 계정 권한 |
| [sql/allow_discharge_guide_ai_edit.sql](sql/allow_discharge_guide_ai_edit.sql) | 기존 이력 테이블에 `ai_edit` 유형 허용 |

| `cdss_demo` 테이블 | 저장하는 내용 |
| --- | --- |
| `discharge_guides` | 안내문 단위의 `generation_request`, 상태를 분리한 `original_response`, 생성 횟수, 예측 스냅샷 |
| `discharge_guide_versions` | C 이력. `(guide_id, version_no)` 고유. 생성·직접 수정·AI 수정·확정과 검토자 기록 |
| `discharge_guide_revision_states` | 정식 C 버전에 연결된 B 상태. 최초 `state_id`는 버전 1 행 사이에서 고유 |
| `discharge_guide_revision_candidates` | UUID 후보 ID, 기준 C/B 버전, 후보 B 버전, 수정 좌표·입력, 후보 내용과 상태, `pending / applied / cancelled` 및 반영한 C 버전 |

기존 DB에는 위 세 SQL 변경이 적용됐습니다. 새 테스트 DB는 [기존 안내문 테이블 SQL](sql/discharge_guides.sql) 적용 후 상태 테이블, 후보 테이블, `ai_edit` 허용 SQL 순서로 준비합니다. 후보 서명은 Backend 내부 전용이며 앱 계정은 후보의 처리 상태와 반영 링크만 갱신할 수 있습니다.

### 신규 C API 계약

공통 경로는 `/patients/{subject_id}/admissions/{hadm_id}/patient-education/{guide_id}`입니다. 요청과 응답은 JSON입니다.

기존 저장본 조회는 공통 경로에서 `/{guide_id}`를 뺀 주소에 `GET`을 보내고, 이력은 그 주소 뒤에 `/history`를 붙여 조회합니다. 저장본 응답의 `latest.version_no`가 현재 화면의 C 기준 버전입니다. `confirmed`에는 기존 확정본이 별도로 들어옵니다.

| 메서드·경로 | 요청 | 성공 응답 |
| --- | --- | --- |
| `POST /revisions` | `expected_version_no`, `target`, `edit` | `201`. `candidate_id`, `guide_id`, `base_c_version_no`, `base_b_version_no`, `b_version_no`, `mode`, `status`, 미리보기용 `guide_content` |
| `GET /revisions/pending` | 본문 없음 | `200`. `{"candidate": null}` 또는 위 후보 정보에 `stale` 추가. `stale: true`이면 반영 요청은 거절되며 후보는 취소할 수 있습니다. |
| `POST /revisions/{candidate_id}/apply` | `expected_version_no`, `reviewer_label`, 선택 `review_note` | `200`. 정식 버전 객체. 새 `version_no`, `guide_content`, `review_status: pending_review`, `change_type: ai_edit` 또는 `manual_edit` |
| `POST /revisions/{candidate_id}/cancel` | 본문 없음 | `200`. `candidate_id`와 `status: cancelled` |

후보 생성 요청 예시:

```json
{
  "expected_version_no": 1,
  "target": {
    "category_id": "EDU_08",
    "block_id": "EDU_08.EDU_08c.2",
    "line_index": 0
  },
  "edit": {
    "mode": "ai",
    "instruction": "환자가 이해하기 쉬운 표현으로 변경"
  }
}
```

- `line_index`는 해당 블록에서 **0부터 시작**합니다. 직접 수정의 `edit`는 `{"mode":"direct","replacement_body":"수정할 교육 문구"}` 형식입니다. 약물명·검사명 등의 별도 표시 라벨을 본문에 덧붙이지 않습니다.
- 반영 시 `expected_version_no`에는 후보의 `base_c_version_no`를 사용하고, `reviewer_label`을 입력합니다. 반영 응답을 최신 버전으로 표시하고 나면 기존 최종 검토와 확정 흐름을 사용합니다. `POST /confirm`은 해당 C 버전과 `reviewed: true`, `reviewer_label`, `review_note`를 받습니다.
- 버전 충돌, 대기 후보 중복과 수정 불가에는 `409`가 반환됩니다. `detail`이 문자열일 수도 있고 B 거절은 `detail.reason`과 `detail.message`를 담은 객체로 반환됩니다. `manual_medication_instruction_blocked`는 차단, `manual_medication_instruction_needs_review`는 의료진의 문구 재확인을 안내합니다. `422`는 입력 검증 오류, `503`은 B 준비 상태 또는 인증 설정, `504`는 응답 시간 초과입니다.
- 브라우저는 C 이력 번호·문장 좌표·수정 입력만 전달합니다. C는 B 인증과 최초 연결 헤더를 구성하고 기술 상태를 내부에 보관합니다. 브라우저에는 후보나 저장본에 필요한 공개 필드만 반환합니다.

### 배포 환경 설정

배포 환경에서는 C Backend에 PostgreSQL 접속 환경변수와 위의 B 교육 API 연결 설정을 주입합니다. Frontend에는 해당 환경에서 브라우저가 접근할 수 있는 C API 주소를 지정합니다.

DB는 해당 환경에 필요한 마이그레이션을 적용한 뒤 `GET /health/db`로 연결을 확인합니다. C Backend 프로세스 상태는 `GET /health`에서 확인할 수 있습니다.

테스트별 기준과 결과는 [검증 결과](TEST_RESULTS.md)의 2026-12-04 기록을 참고합니다.

### 다음 작업 — Frontend 연결

1. [PatientEducationDraft.tsx](../cdss_frontend/src/PatientEducationDraft.tsx)의 AI 수정 버튼과 직접 수정 저장 흐름을 후보 생성 API에 연결합니다. 서명된 안내문에서 기존 `PATCH`는 새 흐름을 안내하는 `409`를 반환합니다. B 서명 상태가 한 번도 발급되지 않은 안내문은 기존 `PATCH`로 직접 수정할 수 있으며 B 수정을 쓰려면 새 초안을 생성합니다.
2. 수정 가능한 좌표를 화면에 표시할 공개 계약을 정합니다. 현재 `edit_map`은 Backend에서만 확인하며, 안내문과 후보 조회 응답에는 수정 가능 좌표 목록이 별도 필드로 제공되지 않습니다. 공개 좌표가 필요하면 서명 상태 대신 허용된 좌표만 투영합니다.
3. 후보 본문과 현재 저장본의 비교, 명시적인 반영·취소, 재조회 후 후보 복구를 구현합니다. 기준이 바뀐 후보는 취소하도록 안내하고, 충돌 시 최신 버전과 대기 후보를 새로 조회합니다.
4. 반영 성공 시 반환된 C 버전으로 화면을 갱신하고 기존 검토 체크 상태를 해제합니다. 이력에 `ai_edit` 라벨을 추가하고, 직접 수정의 `rules_only`와 수동 재검토 항목을 표시합니다. `detail.message`를 읽어 B의 약물 지시 거절과 검토 요청을 구분합니다.
5. 브라우저에서 AI·직접 수정, 미리보기, 반영·취소, 재검토, 시간 초과와 충돌 안내를 검증합니다. AI 문장 개선 품질은 B에 개선을 요청해 둔 상태입니다.

## 참고한 공식 문서

- https://fastapi.tiangolo.com/tutorial/first-steps/
- https://fastapi.tiangolo.com/tutorial/cors/
- https://www.psycopg.org/psycopg3/docs/basic/params.html
