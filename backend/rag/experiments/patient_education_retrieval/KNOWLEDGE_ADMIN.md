# HeartLink v6 지식 확장 관리자

내부 합성 실험 전용 독립 앱이다. 운영 B API, C 및 v5 원본과 별도 프로세스에서 실행한다. 환자 데이터 입력과 환자 배포는 지원하지 않는다.

## 실행과 접속

Python 환경에 기존 RAG 실행 의존성과 FastAPI, Uvicorn, Jinja2, python-multipart가 필요하다. 테스트에는 httpx가 필요하다. 설치된 환경에서 저장소 루트 기준으로 실행한다.

```powershell
$env:HEARTLINK_ADMIN_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host '관리자 토큰' -AsSecureString)).Password
python -m uvicorn knowledge_api:app_from_env --factory --app-dir backend/rag/experiments/patient_education_retrieval --host 127.0.0.1 --port 8766
```

사용자 이름은 `admin`이다. 원격 호스트에는 SSH 터널을 열고 브라우저에서 `http://127.0.0.1:8766/`에 접속한다.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 8766:127.0.0.1:8766 user@host
```

| 환경변수 | 값 |
| --- | --- |
| `HEARTLINK_ADMIN_TOKEN` | 필수 관리자 비밀값 |
| `HEARTLINK_ADMIN_STATE` | 기본값 `.local/knowledge-admin`. 사용자만 읽을 수 있는 경로를 사용 |
| `HEARTLINK_V5_BUNDLE` | 기본값 실험 디렉터리의 `knowledge_v5` |
| `HEARTLINK_V6_AUTHORITY` | 기본값 `.local/v6_authority` |

C 관리 메뉴에는 별도 앱 URL을 여는 링크만 연결한다. 원격 C 환경에서는 접속자가 SSH 터널을 먼저 열어야 한다. C에서 토큰, 쿠키, 환자 식별자 또는 API 응답을 전달하지 않는다. 브라우저는 관리자 앱에서 독립적으로 인증한다.

## 릴리스와 검토

1. ZIP을 업로드하고 목록에서 릴리스를 명시적으로 선택한다. ZIP에는 `rulebase.json`과 `release_record.json`이 필요하다. 같은 ZIP의 동시 재업로드는 한 건으로 기록된다. ZIP과 추출한 필수 파일은 활성화와 사용 시 다시 검증한다.
2. 릴리스 목록에 표시되는 해시를 기준으로 `HEARTLINK_V6_AUTHORITY/<전체 64자리 해시>/`에 권한자가 제공한 `source_permissions.json`, 검증용 원문 참조 파일, 독립 `clinical_decisions.json`을 배치한다. 다른 릴리스의 승인 기록을 복사해 대체하지 않는다.
3. 저장 모델 응답은 같은 권한 디렉터리의 `replay/<guideline>__<rule>.json`에 둔다. 응답은 현재 축소 제안 스키마에 맞아야 한다. 검색 권한 파일 `candidate_permissions.json`이 있어 검색이 허용된 경우에는 해당 실험 DB에 검증 가능한 기존 후보 캐시가 있어야 한다. 앱은 저장 후보와 응답을 재사용하는 모드로만 실행한다.
4. 제안을 확인하고 독립 승인 확인, 등록 또는 보류를 선택한다. 버전 복원 시 현재 승인을 재검증한다. 릴리스별 SQLite 파일과 기록은 별도로 보존된다.
5. 등록 전후 비교는 동일 합성 환자의 버전 0과 활성 버전에서 렌더링된 Direct Lookup 항목과 출처를 표시한다. 구조 검증에는 기존 안내문 검토기를 사용한다. R0083 모의 시연은 검증 가능한 Direct Lookup 제안과 원문 권한이 필요하며, 모의 승인은 시연 요청의 임시 DB에만 적용된다. 신규 RAG는 검토 전용으로 유지된다.

관리 API의 변경 요청에는 인증과 `X-HeartLink-Admin: 1` 헤더가 필요하다. 규칙 변경과 복원 요청에는 목록 API에서 받은 전체 릴리스 해시를 `X-Release-Id`로 전달한다. ZIP과 의료 원문, 권한·승인 기록, DB, 응답 및 토큰은 Git에 추가하지 않는다.

## 테스트

```sh
cd backend/rag/experiments/patient_education_retrieval
python -B -m unittest -v test_knowledge_api test_knowledge_v6 test_knowledge_v5
```
