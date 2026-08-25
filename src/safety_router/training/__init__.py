"""SFT training utilities (TRL + PEFT QLoRA).

Heavy dependencies (torch, transformers, trl, peft, bitsandbytes) are imported
lazily inside functions so this package stays importable in the lightweight uv
environment; training itself runs in a separate conda env.
"""
