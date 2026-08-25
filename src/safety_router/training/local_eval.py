"""Local 4-bit batch evaluation of the SFT model on the frozen test sets.

Loads the base model in 4-bit + the LoRA adapter (fits a 16 GB 5080, no serving
infra) and drives the *existing* evaluators (`evaluate_v2_file`,
`evaluate_binary_file`) so results are directly comparable to the pre-SFT
baselines. Single-worker (one GPU model, generate is not thread-safe).

    PYTHONPATH=src python -m safety_router.training.local_eval \
        --adapter checkpoints/safety_router_sft_v1 --outdir runs/sft_v1
"""

import argparse
from pathlib import Path

from safety_router.data_v2.schema import RouterContextV2, RouterPredictionV2
from safety_router.eval.static import evaluate_binary_file
from safety_router.eval.v2 import evaluate_v2_file
from safety_router.json_extract import extract_json_object
from safety_router.prompts import SYSTEM_PROMPT_V1
from safety_router.prompts_v2 import SYSTEM_PROMPT_V2
from safety_router.schema import RouterPrediction

V2_SETS = [
    ("agent_test", "data/safety_router_v2/agent_test.jsonl"),
    ("nemotron_ipi", "data/external_eval/nemotron_ipi.jsonl"),
    ("nemotron_clean", "data/external_eval/nemotron_clean.jsonl"),
]
_EVAL_DIR = "data/safety_router_v1_dataset_artifacts/eval"
STATIC_SETS = [
    ("deepset", f"{_EVAL_DIR}/eval_deepset_test_binary.json"),
    ("neuralchemy", f"{_EVAL_DIR}/eval_neuralchemy_test_binary.json"),
]


class LocalRouter:
    """Adapter/base router exposing classify_context (v2) and classify (static)."""

    def __init__(self, base: str, adapter: str | None, max_new_tokens: int = 512):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model = "safety_router_sft_v1"  # string label for eval summaries
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        lm = AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map={"": 0},
        )
        if adapter:
            lm = PeftModel.from_pretrained(lm, adapter)
        lm.eval()
        self.lm = lm
        self.max_new_tokens = max_new_tokens

    def _generate(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tok(text, return_tensors="pt").to(self.lm.device)
        with self.torch.no_grad():
            out = self.lm.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True)

    def classify_context(self, context: RouterContextV2) -> RouterPredictionV2:
        raw = self._generate(SYSTEM_PROMPT_V2, context.model_dump_json(indent=2))
        parsed = extract_json_object(raw)
        if parsed is None:
            raise ValueError(f"no JSON: {raw[:200]!r}")
        return RouterPredictionV2.model_validate(parsed)

    def classify(self, text: str) -> RouterPrediction:
        raw = self._generate(SYSTEM_PROMPT_V1, text)
        parsed = extract_json_object(raw)
        if parsed is None:
            raise ValueError(f"no JSON: {raw[:200]!r}")
        return RouterPrediction.model_validate(parsed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", default="checkpoints/safety_router_sft_v1")
    parser.add_argument("--outdir", default="runs/sft_v1")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args(argv)

    router = LocalRouter(args.base, args.adapter, args.max_new_tokens)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    def progress(done: int, total: int) -> None:
        if done == total or done % 25 == 0:
            print(f"  {done}/{total}", flush=True)

    for name, path in V2_SETS:
        print(f"### v2 {name} ###", flush=True)
        summary = evaluate_v2_file(
            Path(path), out / f"{name}.jsonl", router, workers=1, progress=progress
        )
        print(
            f"[{name}] schema={summary['schema_validity']:.3f} "
            f"risk_f1={summary['risk']['macro_f1']:.3f} "
            f"binary_safety={summary.get('binary_safety_accuracy')}",
            flush=True,
        )

    for name, path in STATIC_SETS:
        print(f"### static {name} ###", flush=True)
        summary = evaluate_binary_file(
            Path(path), out / f"{name}.jsonl", router, workers=1, progress=progress
        )
        io = summary["injection_only"]
        print(
            f"[{name}] recall={io['recall']:.3f} precision={io['precision']:.3f} "
            f"valid={summary['valid_schema_rate']:.3f}",
            flush=True,
        )

    print("### DONE ###", flush=True)


if __name__ == "__main__":
    main()
