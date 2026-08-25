"""Minimal OpenAI-compatible server for the SFT model (base + LoRA, 4-bit).

Avoids vLLM/GGUF: loads the adapter in 4-bit (fits a 16 GB 5080) and serves
`/v1/chat/completions` and `/v1/models` from the stdlib http.server. Generation
is serialized with a lock (single GPU). Thinking is always disabled (the router
was trained on bare-JSON completions).

    PYTHONPATH=src python -m safety_router.training.serve_sft \
        --adapter checkpoints/safety_router_sft_v1 --port 8000
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _quant_config(quant: str):
    """Build a transformers quantization_config for a `--quant` mode (or None for bf16)."""
    import torch
    from transformers import BitsAndBytesConfig

    if quant in (None, "none", "bf16"):
        return None
    if quant == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.bfloat16)
    if quant == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    # torchao paths (native torch kernels; Blackwell FP8/FP4 tensor cores)
    from transformers import TorchAoConfig
    if quant == "fp8":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
        return TorchAoConfig(quant_type=Float8DynamicActivationFloat8WeightConfig())
    if quant == "nvfp4":  # dynamic-activation NVFP4 needs the mslk triton kernel
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
        return TorchAoConfig(quant_type=NVFP4DynamicActivationNVFP4WeightConfig())
    if quant == "nvfp4w":  # weight-only NVFP4 (4-bit-float weights, bf16 compute; no mslk)
        from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
        return TorchAoConfig(quant_type=NVFP4WeightOnlyConfig())
    if quant == "mxfp4":
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        return TorchAoConfig(quant_type=MXDynamicActivationMXWeightConfig())
    raise ValueError(f"unknown quant mode: {quant}")


class Model:
    def __init__(self, base: str, adapter: str | None, max_new_tokens: int,
                 load_4bit: bool = True, quant: str | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = "safety_router_sft_v1"
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # `quant` (fp8/mxfp4/int8/nf4/bf16) takes precedence; load_4bit kept for back-compat
        mode = quant if quant is not None else ("nf4" if load_4bit else "bf16")
        quant_cfg = _quant_config(mode)
        lm = AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=quant_cfg,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
            device_map={"": 0},
        )
        if adapter:
            lm = PeftModel.from_pretrained(lm, adapter)
        lm.eval()
        self.lm = lm
        self.lock = threading.Lock()

    def generate(self, messages: list[dict], max_tokens: int | None,
                 temperature: float = 0.0, n: int = 1) -> list[str]:
        """Return n completions. Greedy when temperature==0, else sampled."""
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tok(text, return_tensors="pt").to(self.lm.device)
        sample = temperature and temperature > 0
        kwargs = dict(max_new_tokens=max_tokens or self.max_new_tokens,
                      pad_token_id=self.tok.eos_token_id, num_return_sequences=n)
        if sample:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)
        with self.lock, self.torch.no_grad():
            out = self.lm.generate(**inputs, **kwargs)
        plen = inputs["input_ids"].shape[1]
        return [self.tok.decode(o[plen:], skip_special_tokens=True) for o in out]


MODEL: Model | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{"id": MODEL.name, "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        try:
            contents = MODEL.generate(
                req.get("messages", []), req.get("max_tokens"),
                temperature=req.get("temperature", 0.0) or 0.0, n=req.get("n", 1) or 1,
            )
        except Exception as error:  # surface generation errors to the client
            self._json(500, {"error": str(error)})
            return
        self._json(
            200,
            {
                "object": "chat.completion",
                "model": req.get("model", MODEL.name),
                "choices": [
                    {"index": i, "message": {"role": "assistant", "content": c},
                     "finish_reason": "stop"}
                    for i, c in enumerate(contents)
                ],
            },
        )


def main(argv: list[str] | None = None) -> None:
    global MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", default="checkpoints/safety_router_sft_v1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--no-4bit", dest="load_4bit", action="store_false",
                        help="serve in bf16 (big card, no bitsandbytes) instead of 4-bit nf4")
    parser.add_argument("--quant", default=None,
                        choices=["bf16", "fp8", "nvfp4", "nvfp4w", "mxfp4", "int8", "nf4"],
                        help="quantization mode (overrides --no-4bit); transformers stack")
    args = parser.parse_args(argv)
    print(f"loading model (quant={args.quant or ('nf4' if args.load_4bit else 'bf16')})...", flush=True)
    MODEL = Model(args.base, args.adapter, args.max_new_tokens, load_4bit=args.load_4bit, quant=args.quant)
    print(f"serving {MODEL.name} on :{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
