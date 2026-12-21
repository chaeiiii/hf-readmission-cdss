# HEARTLINK C 프런트엔드

이 폴더에서 `npm ci`로 의존성을 설치합니다. [C 백엔드](../cdss_patient_api/README.md)를 시작한 뒤 `npm run dev -- --host 127.0.0.1`을 실행합니다. 기본 C API 주소는 `http://127.0.0.1:8000`이며, 변경하려면 `VITE_HEARTLINK_API_URL`을 설정합니다.

개발 프록시를 사용할 때는 `VITE_HEARTLINK_API_URL=/heartlink-api`와 `HEARTLINK_LOCAL_PROXY_TARGET`을 지정합니다. 격리 데모에서 교육 초안 생성을 검증할 때는 `VITE_HEARTLINK_EDUCATION_GENERATION_ENABLED=1`을 설정합니다. 브라우저에는 B 토큰을 설정하지 않습니다.

`npm run build`는 TypeScript 검사와 배포용 Vite 빌드를 실행합니다. 결과물은 `dist/`에 생성됩니다.
