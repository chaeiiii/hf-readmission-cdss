# HEARTLINK C API

FastAPI가 가상 입원정보, A의 C2 48시간 예측, B의 퇴원 안내문 생성·수정·확정·인쇄를 연결합니다. 대화형 C2 평가는 격리 데모를 전제로 합니다.

## 실행

1. Python 가상환경을 만들고 이 폴더에서 `python -m pip install -r requirements-dev.txt`를 실행합니다.
2. `.env.example`을 `.env`로 복사합니다. 로컬 PostgreSQL 접속 정보와 승인된 A/B 주소를 채웁니다. 승인된 서비스 자격증명은 서버 환경에만 보관합니다.
3. `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`으로 시작합니다. `GET /health`는 앱 시작을, `GET /health/db`는 기반 DB 테이블을 확인합니다.
4. `python -m pytest`로 백엔드 테스트를 실행합니다. 테스트는 자체 합성 fixture 또는 mock을 사용합니다.

## 격리 PostgreSQL 16

C2 데모에는 `127.0.0.1:56217`의 별도 `heartlink_history_demo` DB가 필요합니다. 이 이름과 포트의 기존 DB를 초기화하지 마세요. 새 로컬 클러스터를 만들 때 PostgreSQL의 `cluster_name`을 `heartlink-c2-demo`로 설정합니다. 별도의 `heartlink_c_app` 로그인 역할을 준비하고, 스키마 소유자 및 클러스터 설정을 조회할 권한이 있는 마이그레이션 역할로 실행합니다. 기반 DDL과 마이그레이션은 환자 행을 설치하지 않습니다.

빈 DB에서 `psql -X -v ON_ERROR_STOP=1 -f <파일>`을 아래 순서로 실행합니다. 기존 개발 DB라면 객체와 제약 조건을 대조해서 필요한 마이그레이션만 적용합니다.

1. `migrations/bootstrap/00_schema.sql`
2. `migrations/bootstrap/add_clinical_history.sql`
3. `migrations/bootstrap/add_c2_demo_predictions.sql`
4. `migrations/bootstrap/add_synthetic_outcomes.sql`
5. `migrations/20261210_admission_metadata.sql`
6. `migrations/20261211_synthetic_outcomes_admission_day.sql`
7. `migrations/20261214_allow_discharge_guide_delete.sql`
8. `migrations/bootstrap/90_app_permissions.sql`

기반 스키마에는 안내문·버전·B 수정 상태·후보 테이블과 `ai_edit` 제약이 이미 있습니다. 마지막 스크립트로 앱 계정에 필요한 DB 권한을 부여합니다. 데이터가 필요한 검증에는 팀에서 승인한 합성 입원·진료계획만 별도로 준비합니다.

## A C2 연동

- `HEARTLINK_C2_DEMO=1`, `HEARTLINK_C2_API_URL=http://127.0.0.1:<모델 포트>`를 설정합니다. 로컬에서 실행한 모델 또는 팀이 승인한 로컬 터널을 사용합니다. A 코드의 접속 허용 조건과 모델 아티팩트 준비는 [A 서비스 문서](../model_api_c2/README.md)를 따릅니다.
- `HEARTLINK_C2_DEMO_DIR`는 팀이 승인한 `c2_retained.json`과 `c2_supplements.json`이 있는 로컬 디렉터리입니다. 비워 두면 이 폴더의 `demo/`를 사용합니다. 이 파일들은 저장소에 포함되어 있지 않습니다.
- C는 A의 `POST /predict-with-explanation` 결과에서 입원·예측 시각, 버전 `C2_48H_FP32_V1`, 분류 임계값 및 SHAP 가산성을 검사합니다. 대화형 평가 전에 합성 DB 행과 fixture의 입원 식별자 및 시각을 맞춥니다.

## B 퇴원 안내문 연동

- `HEARTLINK_C2_EDUCATION=1`, `HEARTLINK_EDUCATION_API_URL`, `HEARTLINK_C_BACKEND_TOKEN`을 설정합니다. B 기본 URL은 경로를 붙이지 않습니다. 토큰은 서버 간 HTTPS 또는 동일 서버 내부 연결로 전달합니다. B의 서명 설정과 접속 제한은 [B 수정 API 계약](../backend/rag/EDUCATION_REVISION_API.md)을 따릅니다.
- `HEARTLINK_C2_EDUCATION_CATALOG`는 승인된 합성 교육 카탈로그 JSON의 로컬 파일 경로입니다. 기본값은 `demo/c2_education_catalog.json`입니다. 각 행은 `is_synthetic: true`, 합성 환자·입원 ID, `clinical_context`, `discharge_plan`을 가져야 합니다. 저장된 C2 평가와 입원·계획을 대조한 뒤 B에 요청하므로 실제 환자 데이터나 S5 출력은 사용하지 않습니다.
- C는 `POST /patient-education`으로 생성합니다. B가 서명된 최초 상태를 반환하면 C가 최초 버전과 함께 저장하고 첫 수정에서 `X-HeartLink-Initial-State-Id`를 사용합니다. AI·직접 수정·삭제는 서버에서 후보를 검증한 뒤 반영하거나 취소합니다. 보관된 예전 버전은 읽을 수 있고, 인쇄 접근은 현재 평가와 일치하며 확정된 버전에 허용됩니다.
