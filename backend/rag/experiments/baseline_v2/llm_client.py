
import requests


class OllamaClient:
    def __init__(
        self,
        model="gemma4:12b",
        base_url="http://127.0.0.1:11434"
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt):
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "think": False,
                "format": "json",
                "keep_alive": "1m",
                "options": {
                    "num_ctx": 8192,
                    "num_predict": 4096,
                    "temperature": 0
                }
            },
            timeout=300
        )

        # Ollama 서버 오류 확인
        if not response.ok:
            raise RuntimeError(
                f"Ollama HTTP {response.status_code}: "
                f"{response.text}"
            )

        result = response.json()

        # 응답이 정상적으로 끝났는지 확인
        if result.get("done_reason") != "stop":
            raise RuntimeError(
                "LLM 응답이 정상 종료되지 않았습니다: "
                f"{result.get('done_reason')}"
            )

        content = result.get("message", {}).get("content", "")

        if not content.strip():
            raise RuntimeError("LLM 응답이 비어 있습니다.")

        return content


if __name__ == "__main__":
    client = OllamaClient()

    answer = client.generate(
        """
        한국어로 답하세요.
        심부전 퇴원교육의 목적을 JSON으로 작성하세요.

        출력 형식:
        {
          "purpose": "한 문장으로 설명"
        }
        """
    )

    print("\n===== LLM 응답 =====")
    print(answer)
