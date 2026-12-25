"""LLM backend abstraction (vLLM / Transformers / LoRA) and deterministic seeding."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

_THINK_OPEN_PLACEHOLDER = "__ZAC_THINK_OPEN__"
_THINK_CLOSE_PLACEHOLDER = "__ZAC_THINK_CLOSE__"


def render_chatml_preserving_think(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Render ChatML without Qwen3's Jinja template stripping `<think>...</think>` from intermediate assistant turns."""
    masked_msgs = []
    for m in messages:
        if m.get("role") == "assistant" and "</think>" in (m.get("content") or ""):
            c = m["content"].replace("<think>", _THINK_OPEN_PLACEHOLDER).replace("</think>", _THINK_CLOSE_PLACEHOLDER)
            masked_msgs.append({"role": "assistant", "content": c})
        else:
            masked_msgs.append(m)

    try:
        prompt = tokenizer.apply_chat_template(
            masked_msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            masked_msgs,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    # Remove empty <think> block injected by Qwen3 when enable_thinking=False so assistant turn starts cleanly
    prompt = prompt.replace("<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_start|>assistant\n")
    prompt = prompt.replace(_THINK_OPEN_PLACEHOLDER, "<think>").replace(_THINK_CLOSE_PLACEHOLDER, "</think>")
    return prompt


def fix_all_seeds(seed: int = 42) -> None:
    """Fix all random seeds for 100% deterministic inference per competition rules."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    try:
        if mp.get_start_method(allow_none=True) != "spawn":
            mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_initialized():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


_VLLM_LORA_RANK_BUCKETS = (64, 128, 256, 512)


def _supports_native_bf16(torch_mod: Any) -> bool:
    """Return True only when CUDA hardware supports native bfloat16 (SM >= 8.0, excluding T4 emulation)."""
    if not torch_mod.cuda.is_available():
        return False
    try:
        if torch_mod.cuda.get_device_capability()[0] < 8:
            return False
    except Exception:
        pass
    try:
        return bool(torch_mod.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch_mod.cuda.is_bf16_supported())


def _resolve_max_lora_rank(lora_path: str | None, override: int | None = None) -> int:
    """Resolve vLLM max_lora_rank from explicit override or adapter_config.json."""
    if override is not None:
        rank = int(override)
        return max(64, rank)

    detected_rank = 64
    if lora_path:
        cfg_path = Path(lora_path) / "adapter_config.json"
        if cfg_path.is_file():
            try:
                import json

                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw_r = cfg.get("r")
                if isinstance(raw_r, int) and raw_r > 0:
                    detected_rank = raw_r
            except Exception:
                detected_rank = 64

    target = max(64, detected_rank)
    for bucket in _VLLM_LORA_RANK_BUCKETS:
        if target <= bucket:
            return bucket
    return target


class LLMBackend:
    """Unified deterministic inference wrapper for vLLM or HuggingFace Transformers (+ optional LoRA)."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-4B",
        lora_path: str | None = None,
        backend: str = "auto",
        max_model_len: int = 16384,
        max_new_tokens: int = 512,
        gpu_memory_utilization: float = 0.68,
        load_in_4bit: bool = False,
        max_lora_rank: int | None = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.lora_path = lora_path
        self.backend = backend
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.gpu_memory_utilization = gpu_memory_utilization
        self.load_in_4bit = load_in_4bit
        self.max_lora_rank = max_lora_rank

        self.tokenizer = None
        self.model = None
        self._vllm_sampling_params = None
        self._vllm_lora_request = None

        self._init_backend()

    def _init_backend(self) -> None:
        from transformers import AutoTokenizer

        tokenizer_path = self.lora_path if self.lora_path and Path(self.lora_path).is_dir() else self.model_name_or_path
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, trust_remote_code=True)

        if self.backend == "auto":
            if self.load_in_4bit:
                self._init_transformers()
            else:
                try:
                    import torch
                    import vllm  # noqa: F401

                    if torch.cuda.is_available():
                        self._init_vllm()
                    else:
                        self._init_transformers()
                except Exception as e:
                    print(f"[LLMBackend] vLLM không khả dụng ({e}). Tự động fallback sang Transformers.")
                    self._init_transformers()
        elif self.backend == "vllm":
            self._init_vllm()
        else:
            self._init_transformers()

    def _init_vllm(self) -> None:
        import torch
        from vllm import LLM as VLLMEngine
        from vllm import SamplingParams

        dtype = "bfloat16" if _supports_native_bf16(torch) else "float16"
        if torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram_gb < 18.0:
                self.max_model_len = min(self.max_model_len, 10240)
                self.gpu_memory_utilization = max(self.gpu_memory_utilization, 0.88)
                print(
                    f"[LLMBackend] Detected {total_vram_gb:.1f} GiB GPU ({dtype}); "
                    f"setting max_model_len={self.max_model_len}, gpu_memory_utilization={self.gpu_memory_utilization:.2f}"
                )
        vllm_kwargs = {
            "model": self.model_name_or_path,
            "max_model_len": self.max_model_len,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": dtype,
            "trust_remote_code": True,
            "seed": 42,
            "enforce_eager": False,
        }
        if self.lora_path and Path(self.lora_path).is_dir():
            from vllm.lora.request import LoRARequest

            resolved_rank = _resolve_max_lora_rank(self.lora_path, override=self.max_lora_rank)
            print(f"[LLMBackend] Enabling LoRA from {self.lora_path} (max_lora_rank={resolved_rank})")
            vllm_kwargs["enable_lora"] = True
            vllm_kwargs["max_lora_rank"] = resolved_rank
            self.model = VLLMEngine(**vllm_kwargs)
            self._vllm_lora_request = LoRARequest("zac_lora", 1, self.lora_path)
        else:
            self.model = VLLMEngine(**vllm_kwargs)
            self._vllm_lora_request = None

        self._vllm_sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.max_new_tokens,
            seed=42,
            stop=["</tool_call>", "<|im_end|>", "<|endoftext|>"],
            include_stop_str_in_output=True,
        )
        self.backend = "vllm"

    def _init_transformers(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        torch_dtype = torch.bfloat16 if _supports_native_bf16(torch) else torch.float16
        if not torch.cuda.is_available():
            torch_dtype = torch.float32

        load_kwargs = {
            "device_map": "auto" if torch.cuda.is_available() else None,
            "trust_remote_code": True,
            "attn_implementation": "sdpa" if torch.cuda.is_available() else None,
        }
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["torch_dtype"] = torch.float16
            print("[LLMBackend] Khởi động model 4-bit (BitsAndBytes NF4) tiết kiệm VRAM.")
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **load_kwargs,
        )
        if self.lora_path and Path(self.lora_path).is_dir():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, self.lora_path)
            if not self.load_in_4bit:
                self.model = self.model.merge_and_unload()
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.model.eval()
        self.backend = "transformers"

    @staticmethod
    def _postprocess_generation(text: str) -> str:
        """Clean EOS markers and trim at the first </tool_call> closing tag."""
        for eos_tok in ("<|im_end|>", "<|endoftext|>"):
            text = text.replace(eos_tok, "")
        text = text.strip()
        if "</tool_call>" in text:
            text = text[: text.find("</tool_call>") + len("</tool_call>")]
        elif "<tool_call>" in text and not text.endswith("</tool_call>"):
            text += "\n</tool_call>"
        return text

    def _prepare_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render ChatML prompt and truncate overflowing intermediate turns without slicing off system/user context."""
        working_msgs = list(messages)
        prompt = render_chatml_preserving_think(
            self.tokenizer,
            working_msgs,
            add_generation_prompt=True,
        )
        max_input_tokens = max(256, self.max_model_len - getattr(self, "max_new_tokens", 512) - 32)
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        # Iteratively drop oldest intermediate (assistant, user) pairs while keeping system + initial user turns
        while len(input_ids) > max_input_tokens and len(working_msgs) > 4:
            working_msgs = working_msgs[:2] + working_msgs[4:]
            prompt = render_chatml_preserving_think(
                self.tokenizer,
                working_msgs,
                add_generation_prompt=True,
            )
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        # Drop single remaining intermediate turn if still over budget
        while len(input_ids) > max_input_tokens and len(working_msgs) > 2:
            working_msgs = working_msgs[:2] + working_msgs[3:]
            prompt = render_chatml_preserving_think(
                self.tokenizer,
                working_msgs,
                add_generation_prompt=True,
            )
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        # Last resort: preserve head of system prompt + tail of user prompt
        if len(input_ids) > max_input_tokens:
            head_len = max_input_tokens // 2
            tail_len = max_input_tokens - head_len
            input_ids = input_ids[:head_len] + input_ids[-tail_len:]
            prompt = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        return prompt

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        """Render ChatML prompt and generate with specified temperature."""
        prompt = self._prepare_prompt(messages)

        if self.backend == "vllm":
            sampling_params = self._vllm_sampling_params
            if temperature > 0.0:
                from vllm import SamplingParams

                sampling_params = SamplingParams(
                    temperature=temperature,
                    top_p=0.9,
                    max_tokens=self.max_new_tokens,
                    stop=["</tool_call>", "<|im_end|>", "<|endoftext|>"],
                    include_stop_str_in_output=True,
                )
            outputs = self.model.generate(
                [prompt],
                sampling_params=sampling_params,
                lora_request=self._vllm_lora_request,
                use_tqdm=False,
            )
            return self._postprocess_generation(outputs[0].outputs[0].text)

        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        stop_token_ids = [
            self.tokenizer.eos_token_id,
            151645,  # <|im_end|>
            151658,  # </tool_call>
            151643,  # <|endoftext|>
        ]
        stop_token_ids = list(set([x for x in stop_token_ids if x is not None]))

        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id": self.tokenizer.eos_token_id,
                "eos_token_id": stop_token_ids,
            }
            if temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9
            else:
                gen_kwargs["do_sample"] = False
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            out_ids = self.model.generate(
                **inputs,
                **gen_kwargs,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        return self._postprocess_generation(text)

    def generate_batch(self, list_of_messages: list[list[dict[str, str]]]) -> list[str]:
        """Batch generation for multiple samples simultaneously via vLLM continuous batching."""
        if not list_of_messages:
            return []

        prompts = [self._prepare_prompt(messages) for messages in list_of_messages]

        if self.backend == "vllm":
            outputs = self.model.generate(
                prompts,
                sampling_params=self._vllm_sampling_params,
                lora_request=self._vllm_lora_request,
                use_tqdm=False,
            )
            return [self._postprocess_generation(out.outputs[0].text) for out in outputs]

        # Fallback to serial generation if transformers backend
        return [self.generate(msgs) for msgs in list_of_messages]
