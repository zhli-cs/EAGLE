#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


import json
import os
import warnings
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from gllava.model import *
from gllava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN


def select_llava_classes(path):
    from gllava.model.language_model.llava_llama import LlavaConfig

    model_type = ""
    try:
        model_type = getattr(AutoConfig.from_pretrained(path), "model_type", "") or ""
    except Exception:
        pass
    name = os.path.basename(str(path).rstrip("/")).lower()
    if "qwen" in model_type.lower() or "qwen" in name:
        if LlavaQwenForCausalLM is None:
            raise ImportError(
                "the qwen backbone needs transformers >= 4.37")
        from gllava.model.language_model.llava_qwen import LlavaQwenConfig
        return LlavaQwenForCausalLM, LlavaQwenConfig
    return LlavaLlamaForCausalLM, LlavaConfig


def checkpoint_has_vision_weights(path):
    prefix = "model.vision_tower."
    for index_name in ("pytorch_model.bin.index.json", "model.safetensors.index.json"):
        index_path = os.path.join(path, index_name)
        if os.path.isfile(index_path):
            try:
                with open(index_path) as f:
                    return any(k.startswith(prefix) for k in json.load(f)["weight_map"])
            except Exception as e:
                warnings.warn(f"could not read {index_path} ({e}); assuming vision weights present")
                return True

    for name in ("pytorch_model.bin", "model.safetensors"):
        weight_path = os.path.join(path, name)
        if not os.path.isfile(weight_path):
            continue
        try:
            if name.endswith(".safetensors"):
                from safetensors import safe_open
                with safe_open(weight_path, framework="pt") as f:
                    return any(k.startswith(prefix) for k in f.keys())
            # mmap: reads the pickle metadata, not the tensor payload
            sd = torch.load(weight_path, map_location="cpu", mmap=True, weights_only=True)
            return any(k.startswith(prefix) for k in sd)
        except Exception as e:
            warnings.warn(f"could not inspect {weight_path} ({e}); assuming vision weights present")
            return True
    return True


def tokenizer_use_fast(path):
    return os.path.isdir(path) and not os.path.isfile(os.path.join(path, 'tokenizer.model'))


def is_multimodal_checkpoint(path):
    cfg = os.path.join(path, "config.json")
    if not os.path.isfile(cfg):
        return False
    try:
        config = json.load(open(cfg))
    except Exception:
        return False
    return "mm_vision_tower" in config or "llava" in str(config.get("model_type", "")).lower()


def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda"):
    kwargs = {"device_map": device_map}
    is_llava = 'llava' in model_name.lower() or is_multimodal_checkpoint(model_path)

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if is_llava:
        # Load LLaVA model
        if 'lora' in model_name.lower() and model_base is None:
            warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument. Detailed instruction: https://github.com/haotian-liu/LLaVA#launch-a-model-worker-lora-weights-unmerged.')
        if 'lora' in model_name.lower() and model_base is not None:
            model_cls, config_cls = select_llava_classes(model_path)
            # lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
            lora_cfg_pretrained = config_cls.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=tokenizer_use_fast(model_base))
            print('Loading LLaVA from base model...')
            model = model_cls.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)
            token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
            if model.lm_head.weight.shape[0] != token_num:
                model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))
                model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))

            print('Loading additional LLaVA weights...')
            if os.path.exists(os.path.join(model_path, 'non_lora_trainables.bin')):
                non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_trainables.bin'), map_location='cpu')
            else:
                # this is probably from HF Hub
                from huggingface_hub import hf_hub_download
                def load_from_hf(repo_id, filename, subfolder=None):
                    cache_file = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        subfolder=subfolder)
                    return torch.load(cache_file, map_location='cpu')
                non_lora_trainables = load_from_hf(model_path, 'non_lora_trainables.bin')
            non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
            if any(k.startswith('model.model.') for k in non_lora_trainables):
                non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
            model.load_state_dict(non_lora_trainables, strict=False)
            if os.path.exists(os.path.join(model_base, 'mm_projector.bin')):
                print('Loading mm projector weights...')
                mm_projector_weights = torch.load(os.path.join(model_base, 'mm_projector.bin'), map_location='cpu')
                mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
                model.load_state_dict(mm_projector_weights, strict=False)
            from peft import PeftModel
            print('Loading LoRA weights...')
            model = PeftModel.from_pretrained(model, model_path)
            print('Merging LoRA weights...')
            model = model.merge_and_unload()
            print('Model is loaded...')
        elif model_base is not None:
            # this may be mm projector only
            print('Loading LLaVA from base model...')
            if 'mpt' in model_name.lower():
                if not os.path.isfile(os.path.join(model_path, 'configuration_mpt.py')):
                    shutil.copyfile(os.path.join(model_base, 'configuration_mpt.py'), os.path.join(model_path, 'configuration_mpt.py'))
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=True)
                cfg_pretrained = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
                model = LlavaMPTForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=tokenizer_use_fast(model_base))
                cfg_pretrained = AutoConfig.from_pretrained(model_path)
                model = select_llava_classes(model_path)[0].from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)

            mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
            mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
            model.load_state_dict(mm_projector_weights, strict=False)
        else:
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = LlavaMPTForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=tokenizer_use_fast(model_path))
                model = select_llava_classes(model_path)[0].from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
    else:
        # Load language model
        if model_base is not None:
            # PEFT model
            from peft import PeftModel
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print(f"Merging weights")
            model = model.merge_and_unload()
            print('Convert to FP16...')
            model.to(torch.float16)
        else:
            use_fast = False
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    image_processor = None

    if is_llava:
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not checkpoint_has_vision_weights(model_path):
            print(f"{model_path} ships no vision tower; forcing a load of {vision_tower.vision_tower_name}")
            vision_tower.is_loaded = False
        vision_tower.load_model()
        vision_tower.to(device=device, dtype=torch.float16)

        bad = [n for n, p in vision_tower.named_parameters() if not torch.isfinite(p).all()]
        if bad:
            raise RuntimeError(
                f"vision tower has non-finite weights after loading ({len(bad)} tensors, "
                f"e.g. {bad[:3]}). It would emit NaN features and answer everything with "
                f"<unk>. Checkpoint: {model_path}"
            )
        image_processor = vision_tower.image_processor

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
