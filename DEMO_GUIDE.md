# HeartLink v6 합성 시연

## GPU 서버 반영과 사전 확인

아래 서버 명령은 배포 승인을 받은 뒤 별도 합성 시연 체크아웃에서 실행한다. 현재 작업은 아직 Git에 커밋되지 않았으므로 기존 원격 브랜치를 갱신하는 것만으로는 반영되지 않는다.

로컬 저장소에서 검토용 패치와 신규 파일 아카이브를 만든다.

```powershell
git rev-parse HEAD
git diff HEAD --binary --output="$env:TEMP/heartlink-v6-demo.patch" -- backend/rag
tar -cf "$env:TEMP/heartlink-v6-demo-new.tar" DEMO_GUIDE.md backend/rag/experiments/patient_education_retrieval/knowledge_runtime.py
scp "$env:TEMP/heartlink-v6-demo.patch" "$env:TEMP/heartlink-v6-demo-new.tar" '<사용자>@<GPU호스트>:~/'
```

GPU 서버의 별도 합성 체크아웃에서 로컬 기준 커밋과 일치하고 작업 트리가 깨끗한지 확인한 후 반영한다.

```bash
git status --short --branch
git rev-parse HEAD
git apply --check ~/heartlink-v6-demo.patch
tar -tf ~/heartlink-v6-demo-new.tar
# 기준 커밋, 깨끗한 작업 트리, 아카이브의 두 파일을 확인한 뒤 실행
git apply ~/heartlink-v6-demo.patch
tar --keep-old-files -xf ~/heartlink-v6-demo-new.tar
```

관리자와 B 양쪽 터미널에 같은 절대 경로와 모드를 설정한다. 아래는 저장소 루트에서 실행하는 예시다.

```bash
export HEARTLINK_ADMIN_STATE="$PWD/.local/v6-demo"
export HEARTLINK_V5_BUNDLE="$PWD/backend/rag/experiments/patient_education_retrieval/knowledge_v5"
export HEARTLINK_V6_AUTHORITY="$PWD/.local/v6_authority"
export HEARTLINK_V5_INDEX="$PWD/.local/knowledge_v5_index"
export HEARTLINK_V6_MOCK_APPROVAL=1 HEARTLINK_KNOWLEDGE_PROFILE=v6
python - <<'PY'
import os
from pathlib import Path
from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    ExperimentRetriever, SourcePermissions, _internal_chunks, read,
)
bundle = Path(os.environ["HEARTLINK_V5_BUNDLE"])
index = Path(os.environ["HEARTLINK_V5_INDEX"])
chunks = bundle / "chunks.json"
permissions = SourcePermissions(bundle / "permissions.json", bundle / "catalog.json", chunks)
if not (index / "documents.faiss").is_file():
    raise SystemExit("기존 documents.faiss 파일이 없습니다.")
ExperimentRetriever(index, _internal_chunks(read(chunks)), permissions)._load_metadata()
print("v5 권한·카탈로그/chunks 해시 및 인덱스 manifest/metadata 확인 완료")
PY
```

별도 터미널에서 아래 프로세스를 실행한다. 관리자에서 릴리스를 활성화하고 출처 권한을 준비한 뒤 B의 상태를 확인한다. 상태 확인은 안내문 생성을 호출하지 않는다.

```bash
# 관리자 터미널
read -rs -p '관리자 토큰: ' HEARTLINK_ADMIN_TOKEN; printf '\n'
export HEARTLINK_ADMIN_TOKEN
python -m uvicorn knowledge_api:app_from_env --factory --app-dir backend/rag/experiments/patient_education_retrieval --host 127.0.0.1 --port 8766
# B 터미널
python -m uvicorn backend.rag.education_api:app --host 127.0.0.1 --port 8767
# 상태 확인용 터미널
curl -fsS http://127.0.0.1:8767/health
```

## 실행

저장소 루트의 기존 Python 환경에서 별도 합성 실험 인스턴스를 실행한다. 두 터미널에 같은 관리자 상태 경로, v5 번들, 출처 권한 경로를 설정한다. 모의 승인 모드는 상태 경로 아래 `mock-synthetic` 저장소를 사용한다.

```powershell
$env:HEARTLINK_ADMIN_STATE = "$PWD/.local/v6-demo"
$env:HEARTLINK_V5_BUNDLE = "$PWD/backend/rag/experiments/patient_education_retrieval/knowledge_v5"
$env:HEARTLINK_V6_AUTHORITY = "$PWD/.local/v6_authority"
$env:HEARTLINK_V6_MOCK_APPROVAL = "1"
```

관리자 터미널에서 토큰을 입력한 뒤 실행한다.

```powershell
$env:HEARTLINK_ADMIN_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host '관리자 토큰' -AsSecureString)).Password
python -m uvicorn knowledge_api:app_from_env --factory --app-dir backend/rag/experiments/patient_education_retrieval --host 127.0.0.1 --port 8766
```

B 터미널에서 기존 합성 실험 설정과 검증된 v5 인덱스 경로를 사용한다. 다음은 실제 촬영 환경에서만 실행할 명령이다.

```powershell
$env:HEARTLINK_KNOWLEDGE_PROFILE = "v6"
$env:HEARTLINK_V5_INDEX = "$PWD/.local/knowledge_v5_index"
python -m uvicorn backend.rag.education_api:app --host 127.0.0.1 --port 8767
```

관리자는 `http://127.0.0.1:8766/`에서 사용자 이름 `admin`으로 로그인한다. 촬영용 C는 별도 B 주소 `http://127.0.0.1:8767`에 연결한다. 원격이면 관리자 접속에 SSH 터널을 사용한다. 모의 모드는 합성 실험 전용이며, 독립 의료진 승인 모드는 두 터미널에서 `HEARTLINK_V6_MOCK_APPROVAL`을 해제한 별도 세션으로 실행한다.

## 화면 순서

1. 촬영 전에 승인된 규칙 ZIP을 업로드하고 릴리스를 활성화한다. 권한자가 제공한 출처 승인과 검증 원문을 `HEARTLINK_V6_AUTHORITY/<릴리스 전체 해시>/`에 준비한다. 릴리스의 활성 지식 버전이 0인지 확인한다.
2. C에서 적용 조건을 충족하는 합성 환자의 기존 안내문을 생성하고 보존한다. 환자·임상정보·예측·확정 퇴원 계획 요청 전체를 전후에 동일하게 사용한다.
3. 촬영 중 강사 서비스에서 내보낸 동일 ZIP을 다시 올리거나, 새 릴리스라면 출처 권한을 준비한 뒤 선택한다. 관리자에서 규칙을 선택하고 기존 KN 검색과 중복 후보를 확인한다.
4. 저장된 replay로 제안을 생성하거나 검토한 제안 JSON을 저장한다. 모의 승인 저장소를 확인한 후 **합성 실험 모의 승인**, **등록 및 활성화**를 누른다. 활성 버전, 신규 KN·EDU, 교육 목표, 조건, 출처를 확인한다.
5. C에서 같은 요청으로 안내문을 새로 생성한다. 신규 교육·출처와 응답의 지식 버전을 확인하고 기존 결과와 비교한다. 관리자 비교 화면은 버전 0과 활성 버전의 보조 비교이며 C의 실제 전후 결과는 각각 보존한다.
6. 반복 촬영 전에는 관리자에서 **버전 0 → 선택 버전 복원**을 누른다. 이후 등록된 버전으로 다시 복원하면 같은 활성화를 재현할 수 있다. 등록 버튼부터 다시 찍으려면 새 합성 실험 상태 경로에서 준비 절차를 반복한다.

C 확인 항목은 응답의 `composed_guide.categories` 동적 렌더링, `evidence_sources` 연결, 동일 요청 재생성, 전후 안내문과 `knowledge_version` 별도 보존이다. 이전 안내문의 수정은 활성 지식 버전이 바뀌면 409로 거절될 수 있다.
