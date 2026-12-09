"""Optional FastAPI inference proxy for the ThinkTank Live Playground."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from thinktank.prompts import build_messages

app = FastAPI(title="ThinkTank Inference API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("THINKTANK_CORS_ORIGINS", "*").split(","),
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

_MODEL_CACHE: dict[str, Any] = {}


class CompareRequest(BaseModel):
    problem: str = Field(..., min_length=3, max_length=2000)
    max_new_tokens: int = Field(default=512, ge=32, le=1024)


def _generate_local(model_id: str, problem: str, max_new_tokens: int) -> str:
    """Lazy-load a transformers model and generate a single response."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in _MODEL_CACHE:
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map="auto", use_kernels=False
        )
        mdl.eval()
        _MODEL_CACHE[model_id] = (tok, mdl)

    tok, mdl = _MODEL_CACHE[model_id]
    prompt = (
        tok.apply_chat_template(build_messages(problem), tokenize=False, add_generation_prompt=True)
        if getattr(tok, "chat_template", None)
        else problem
    )
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/compare")
def compare(req: CompareRequest) -> dict[str, str]:
    """Compare base model vs ThinkTank checkpoint on a single math problem."""
    base_id = os.getenv("THINKTANK_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    rl_id = os.getenv("THINKTANK_RL_MODEL", base_id)
    try:
        base_out = _generate_local(base_id, req.problem, req.max_new_tokens)
        rl_out = (
            base_out
            if rl_id == base_id
            else _generate_local(rl_id, req.problem, req.max_new_tokens)
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"base_output": base_out, "thinktank_output": rl_out}
