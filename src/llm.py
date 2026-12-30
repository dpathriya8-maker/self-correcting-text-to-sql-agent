"""LLM wrappers. Every LLM here has ONE method: generate(prompt, temperature, seed) -> text.

OllamaLLM : a real open-source model served by Ollama (Kaggle T4 or a local machine). Free, no API key.
FakeLLM   : a scripted stand-in for tests and the offline demo (no GPU needed).
"""
import re                           # [library] regular expressions, to pull SQL out of a reply


class OllamaLLM:
    """Talks to a running Ollama server (`ollama serve`), e.g. model 'qwen2.5-coder:7b'."""

    def __init__(self, model="qwen2.5-coder:7b", host="http://localhost:11434", num_ctx=8192):
        import ollama                                   # [library] official Ollama Python client
        self.model = model
        self.client = ollama.Client(host=host)
        self.num_ctx = num_ctx                          # context window; BIRD schemas are long
        self.calls = 0                                  # how many times we hit the model (cost)

    def generate(self, prompt, temperature=0.0, seed=0, max_tokens=512):
        self.calls += 1
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": temperature, "seed": seed,
                     "num_predict": max_tokens, "num_ctx": self.num_ctx},
        )
        return response["message"]["content"]


class FakeLLM:
    """Returns scripted answers so we can test the agent without a GPU.

    rules = list of (keyword, answers). The first rule whose keyword appears in the prompt wins;
    answers are handed out one by one (the last one repeats).
    """

    def __init__(self, rules, default="SELECT 1"):
        self.rules = [(keyword, list(answers)) for keyword, answers in rules]
        self.default = default
        self.calls = 0
        self.prompts = []                               # kept so tests can inspect what we sent

    def generate(self, prompt, temperature=0.0, seed=0, max_tokens=512):
        self.calls += 1
        self.prompts.append(prompt)
        for keyword, answers in self.rules:
            if keyword in prompt:
                return answers.pop(0) if len(answers) > 1 else answers[0]
        return self.default


def extract_sql(text):
    """Pull the SQL out of an LLM reply.

    '```sql\\nSELECT 1;\\n```'  -> 'SELECT 1'
    'Answer: SELECT a FROM t;'  -> 'SELECT a FROM t'
    """
    if not text:
        return ""
    fenced = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        candidate = fenced[-1]                          # the last code block is usually the final answer
    else:
        match = re.search(r"\b(WITH|SELECT)\b.*", text, flags=re.S | re.I)
        candidate = match.group(0) if match else ""
    candidate = candidate.strip()
    if ";" in candidate:
        candidate = candidate.split(";")[0]             # keep only the first statement
    return candidate.strip()
