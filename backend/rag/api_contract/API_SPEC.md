# HeartLink 환자 교육 자료 생성 API 연동 안내

## 1. API 개발 현황

- 담당: B — RAG·LLM
- 생성 모델: gemma4:12b
- 임베딩 모델: BAAI/bge-m3
- 근거 조회: Direct Lookup 및 RAG
- 생성 대상: 환자별 퇴원 교육 자료
- 입력 정보: 환자 임상정보, C2 또는 기존 S5 예측 결과 및 SHAP, 확정 퇴원 관리 정보
- API 구현 및 내부 HTTP 기능 검증 완료
- 합성 환자 기반 내부 테스트 전용

## 2. 공유 파일

| 파일명 | 내용 |
|---|---|
| request_example.json | 교육 자료 생성 요청 JSON 예시 |
| response_example.json | 교육 자료 생성 응답 JSON 예시 |
| API_SPEC.md | API 호출 및 응답 명세서 |
| INPUT_SPEC.md | 입력 데이터 세부 규격 |
| API_TEST_REPORT.md | API 기능 검증 결과 |

JSON 예시는 합성 환자 기반이며 실제 환자의 임상정보가 아닙니다. 응답 예시는 기존 생성 실험 결과입니다.

## 3. API 접속 및 호출 방법

- Base URL: 네트워크 접근 설정 후 공유 예정
- Port: 8002
- Content-Type: application/json
- 권장 초기 테스트 timeout: 600초

| Method | Endpoint | 기능 |
|---|---|---|
| GET | /health | 서버 설정 및 권한 상태 확인 |
| POST | /patient-education | 환자별 교육 자료 생성 |
| GET | /docs | Swagger API 문서 |
| GET | /openapi.json | OpenAPI 명세 |

현재 교육 자료 생성은 동기식으로 처리하며 단일 서버 프로세스에서 동시에 한 건의 생성 요청만 허용합니다.

## 4. 요청 데이터

| 필드 | 자료형 | 설명 |
|---|---|---|
| subject_id | string 또는 integer | 환자 ID |
| hadm_id | string 또는 integer | 입원 ID |
| is_synthetic | boolean | 합성 환자 여부. true 필수 |
| clinical_context | object | 환자 임상정보 |
| model_result | object | C2 또는 기존 S5 예측 결과 및 SHAP |
| discharge_plan | object | 확정 퇴원 관리 정보 |

A의 API 응답은 model_result에 포함하여 전달합니다. C2_48H_FP32_V1은 보정된 risk_probability와 임계값 0.33을 사용하고, 기존 S5 지원은 유지합니다. B의 요청 구조와 생성·AI 수정 엔드포인트는 변경하지 않습니다.

원본 SHAP과 최소 필터링된 구조화 SHAP은 내부 입력 문맥에 분리하여 보존합니다. 세부 규격은 INPUT_SPEC.md의 3절을 따릅니다. 기존 교육 생성·검증·우선교육 정책과 응답 구조는 유지하며, 새로운 교육 목표·프롬프트·Agent 기능이나 반복 예측·자동 갱신은 추가하지 않습니다.

## 5. 응답 데이터

| 필드 | 설명 |
|---|---|
| subject_id | 환자 ID |
| hadm_id | 입원 ID |
| status | 교육 자료 생성 상태 |
| risk_policy | 관리군 및 추가 추적 관리 필요 여부 |
| education_categories | 교육 영역별 생성 결과 |
| evidence_sources | 교육 내용의 근거 출처 |
| confirmed_clinical_plan | 확정 퇴원 관리 정보 |
| priority_education | SHAP 기반 중점 교육 |
| withheld_modules | 생성 보류 교육 항목 |
| validation | 생성 결과 검증 상태 |
| composed_guide | 최종 교육 안내서 구성 |
| requires_clinician_review | 의료진 검토 필요 여부 |
| patient_release_enabled | 환자 직접 제공 허용 여부 |

프론트엔드에서는 composed_guide를 교육 안내서 구성에 활용할 수 있습니다.

## 6. HTTP 응답 코드

| 상태 코드 | 설명 |
|---|---|
| 200 | 요청 처리 및 결과 반환 |
| 422 | 필수 입력 누락, 데이터 불일치 또는 허용되지 않은 요청 |
| 500 | 내부 생성 또는 설정 오류 |
| 503 | 서버 설정 확인 실패(/health) 또는 생성 작업 진행 중 |

HTTP 200은 의료진의 최종 승인이나 모든 교육 항목의 생성 성공을 의미하지 않습니다. status, validation 및 withheld_modules를 함께 확인해야 합니다.

## 7. API 검증 결과

| 검증 항목 | 결과 |
|---|---|
| S5 응답 변환 기본 테스트 | 9/9 PASS |
| 기존 합성 환자 입력 호환성 | 10/10 PASS |
| HTTP 상태 확인 | PASS |
| 잘못된 요청 차단 | PASS |
| 표준관리군 교육 자료 생성 | PASS |
| 집중관리군 및 SHAP 중점 교육 생성 | PASS |
| A의 S5 응답 예시 형식 호환성 | PASS |
| 최종 교육 안내서 구성 | PASS |

교육 자료 생성 HTTP 테스트 3건의 평균 응답 시간은 약 191.2초입니다.

실제 A 서버의 예측 결과 및 C 백엔드와의 통합 검증은 별도로 진행합니다.

## 8. 사용 제한

- 합성 환자 기반 내부 교육용 테스트 전용
- 실제 임상 사용 비활성화
- 환자 직접 제공 비활성화
- 의료진 검토 필수
- 외부 배포 금지
- SHAP은 예측 기여도를 의미하며 임상적 인과관계를 의미하지 않음

## 9. 네트워크 접근 제한

- 같은 호스트에서는 B를 `--host 127.0.0.1 --port 8002`로 실행합니다. API 주소 예시는 `http://127.0.0.1:8002`입니다.
- C가 다른 호스트에 있으면 B의 `--host`에 C가 접근할 수 있는 B의 내부 인터페이스 IP를 지정합니다. C의 `HEARTLINK_EDUCATION_API_URL`에는 원격 C에서 접근 가능한 B의 기본 URL을 지정합니다.
- 기본 허용 IP는 `127.0.0.1`입니다. B의 `HEARTLINK_EDUCATION_ALLOWED_CLIENT_IPS`에는 B가 실제 연결에서 보는 원격 C 백엔드의 승인된 출발지 IP를 쉼표로 구분해 추가합니다.
- 허용되지 않은 IP의 요청: HTTP 403 Access denied
- Uvicorn은 `--no-proxy-headers`로 실행합니다. 접근 제한은 실제 연결 IP를 기준으로 검사합니다.
- 내부 합성 환자 테스트 전용 접근 제한이며 별도의 사용자 인증을 대체하지 않음

네트워크 접근 제한 코드는 구현되었으며 실제 적용 및 접속 검증은 서버 재실행 후 진행한다.
