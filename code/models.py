"""Bedrock model registry for the E1 and E2 runs.

Prices are USD per 1M tokens (input, output), standard on-demand tier, from the public AWS Price List
read on 2026-11-14 (internal pricing audit).
`region` is where the id is invocable on demand or through a cross-region profile.
`series` groups models for the generation and size comparisons; `order` is the position inside a series.
"""

E1 = "us-east-1"
W2 = "us-west-2"

# Removed after the pilot of 2026-11-14: meta.llama3-70b-instruct-v1:0, us.meta.llama3-1-70b-instruct-v1:0 and
# us.meta.llama3-1-8b-instruct-v1:0 return "Access denied. This Model is marked by provider as Legacy and you have
# not been actively using the model in the last 30 days" and cannot be invoked from this account.
# key: (model_id, region, family, series, order, label, price_in, price_out, legacy)
_ROWS = [
    ("llama3.3-70b", "us.meta.llama3-3-70b-instruct-v1:0", E1, "Meta", "llama-70b", 3, "Llama 3.3 70B", 0.72, 0.72, True),
    ("llama4-maverick", "us.meta.llama4-maverick-17b-instruct-v1:0", E1, "Meta", "llama-70b", 4, "Llama 4 Maverick", 0.24, 0.97, True),
    ("mistral-large-2402", "mistral.mistral-large-2402-v1:0", E1, "Mistral", "mistral-large", 1, "Mistral Large 24.02", 4.00, 12.00, False),
    ("mistral-large-2407", "mistral.mistral-large-2407-v1:0", W2, "Mistral", "mistral-large", 2, "Mistral Large 24.07", 2.00, 6.00, False),
    ("mistral-large-3", "mistral.mistral-large-3-675b-instruct", E1, "Mistral", "mistral-large", 3, "Mistral Large 3", 0.50, 1.50, False),
    ("ministral-3b", "mistral.ministral-3-3b-instruct", E1, "Mistral", "ministral", 1, "Ministral 3B", 0.10, 0.10, False),
    ("ministral-8b", "mistral.ministral-3-8b-instruct", E1, "Mistral", "ministral", 2, "Ministral 8B", 0.15, 0.15, False),
    ("ministral-14b", "mistral.ministral-3-14b-instruct", E1, "Mistral", "ministral", 3, "Ministral 14B", 0.20, 0.20, False),
    ("deepseek-v3.1", "deepseek.v3-v1:0", W2, "DeepSeek", "deepseek", 1, "DeepSeek V3.1", 0.58, 1.68, False),
    ("deepseek-v3.2", "deepseek.v3.2", E1, "DeepSeek", "deepseek", 2, "DeepSeek V3.2", 0.62, 1.85, False),
    ("glm-4.7", "zai.glm-4.7", E1, "Z.AI", "glm", 1, "GLM 4.7", 0.60, 2.20, False),
    ("glm-5", "zai.glm-5", E1, "Z.AI", "glm", 2, "GLM 5", 1.00, 3.20, False),
    ("minimax-m2", "minimax.minimax-m2", E1, "MiniMax", "minimax", 1, "MiniMax M2", 0.30, 1.20, False),
    ("minimax-m2.1", "minimax.minimax-m2.1", E1, "MiniMax", "minimax", 2, "MiniMax M2.1", 0.30, 1.20, False),
    ("minimax-m2.5", "minimax.minimax-m2.5", E1, "MiniMax", "minimax", 3, "MiniMax M2.5", 0.30, 1.20, False),
    ("nova-micro", "amazon.nova-micro-v1:0", E1, "Amazon", "nova", 1, "Nova Micro", 0.035, 0.14, False),
    ("nova-lite", "amazon.nova-lite-v1:0", E1, "Amazon", "nova", 2, "Nova Lite", 0.06, 0.24, False),
    ("nova-pro", "amazon.nova-pro-v1:0", E1, "Amazon", "nova", 3, "Nova Pro", 0.80, 3.20, False),
    ("nova-2-lite", "us.amazon.nova-2-lite-v1:0", E1, "Amazon", "nova", 4, "Nova 2 Lite", 0.33, 2.75, False),
    ("gemma3-4b", "google.gemma-3-4b-it", E1, "Google", "gemma3", 1, "Gemma 3 4B", 0.04, 0.08, False),
    ("gemma3-12b", "google.gemma-3-12b-it", E1, "Google", "gemma3", 2, "Gemma 3 12B", 0.09, 0.29, False),
    ("gemma3-27b", "google.gemma-3-27b-it", E1, "Google", "gemma3", 3, "Gemma 3 27B", 0.23, 0.38, False),
    ("gpt-oss-20b", "openai.gpt-oss-20b-1:0", E1, "OpenAI (open weight)", "gpt-oss", 1, "gpt-oss 20B", 0.07, 0.30, False),
    ("gpt-oss-120b", "openai.gpt-oss-120b-1:0", E1, "OpenAI (open weight)", "gpt-oss", 2, "gpt-oss 120B", 0.15, 0.60, False),
    ("qwen3-32b", "qwen.qwen3-32b-v1:0", E1, "Qwen", "qwen3", 1, "Qwen3 32B", 0.15, 0.60, False),
    ("qwen3-235b", "qwen.qwen3-235b-a22b-2507-v1:0", W2, "Qwen", "qwen3", 2, "Qwen3 235B", 0.22, 0.88, False),
    ("kimi-k2.5", "moonshotai.kimi-k2.5", E1, "Moonshot", "kimi", 1, "Kimi K2.5", 0.60, 3.00, False),
    ("nemotron-super-120b", "nvidia.nemotron-super-3-120b", E1, "NVIDIA", "nemotron", 1, "Nemotron Super 120B", 0.15, 0.65, False),
]

MODELS = {
    r[0]: dict(key=r[0], model_id=r[1], region=r[2], family=r[3], series=r[4], order=r[5], label=r[6],
               price_in=r[7], price_out=r[8], legacy=r[9])
    for r in _ROWS
}


# Models whose reasoning cannot be turned off and that write long reasoning before the answer (pilot: 570 to 1,350
# output tokens per call, truncations at 2,048). They get a larger output cap.
MAX_TOKENS = {"minimax-m2": 4096, "minimax-m2.1": 4096, "minimax-m2.5": 4096}
DEFAULT_MAX_TOKENS = 2048

# Output tokens per call used to size the per-model cost caps (run_stage.py). Most models answer in about six
# tokens; the values below are for models that write reasoning first and for longer answers. The gpt-oss values are
# pilot means with a margin. The MiniMax values are the means of the 200-call check at the 4,096-token cap
# (581, 1,402 and 1,719 tokens for M2.1, M2 and M2.5) plus one tenth.
EST_OUT_TOKENS = {"minimax-m2": 1540, "minimax-m2.1": 640, "minimax-m2.5": 1890, "gpt-oss-20b": 280,
                  "gpt-oss-120b": 220, "nova-2-lite": 25, "deepseek-v3.1": 30}
DEFAULT_EST_OUT_TOKENS = 20

# The 200-call check before the main run (2026-11-14, prompts outside the design, output cap 4,096): MiniMax M2.1
# returned a score in all 200 calls; MiniMax M2.5 in 92% and MiniMax M2 in 75%, and every answer without a score had
# been cut at the cap. The rule fixed beforehand was a parse rate of at least 95%, so these two models are not run.
FAILED_OUTPUT_CHECK = ["minimax-m2", "minimax-m2.5"]

# The confirmatory panel: the newest model of each of the eleven providers on the list, plus Nova Pro, because the
# newest Amazon generation on the list (Nova 2) has only a Lite model. The rule conditions run on this panel only.
# MiniMax M2.5 failed the 200-call check, so MiniMax M2.1 takes its place, as the plan fixed beforehand; nothing is
# replaced once the main run has started.
RULE_PANEL = ["llama4-maverick", "mistral-large-3", "deepseek-v3.2", "glm-5", "minimax-m2.1", "nova-pro",
              "nova-2-lite", "gemma3-27b", "gpt-oss-120b", "qwen3-235b", "kimi-k2.5", "nemotron-super-120b"]

# Paraphrase check: four panel models from four providers that return no reasoning text.
PARA_PANEL = ["llama4-maverick", "mistral-large-3", "nova-pro", "qwen3-235b"]

# E2 illustration (already run on 2026-11-14, before the panel was revised).
E2_MODELS = ["llama3.3-70b", "mistral-large-3", "deepseek-v3.2", "glm-5", "nova-pro", "gemma3-27b", "gpt-oss-120b",
             "qwen3-235b"]

# Silence verifiers: two models outside the evaluated list.
VERIFIERS = {
    "qwen3-next-80b": dict(model_id="qwen.qwen3-next-80b-a3b", region=E1, price_in=0.14, price_out=1.20),
    "llama4-scout": dict(model_id="us.meta.llama4-scout-17b-instruct-v1:0", region=E1, price_in=0.17, price_out=0.66),
}


def cost_usd(key, input_tokens, output_tokens):
    m = MODELS.get(key) or VERIFIERS[key]
    return (input_tokens * m["price_in"] + output_tokens * m["price_out"]) / 1e6


if __name__ == "__main__":
    for k, m in MODELS.items():
        print(f"{k:22s} {m['model_id']:48s} {m['region']} in={m['price_in']} out={m['price_out']} legacy={m['legacy']}")
    print(len(MODELS), "models")
