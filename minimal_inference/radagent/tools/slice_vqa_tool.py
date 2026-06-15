import base64
import os
from typing import List

import numpy as np
import requests
import torch
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()


def visible_gpu_count(default=2):
    visible_devices = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible_devices:
        return default
    return max(1, len([part for part in visible_devices.split(",") if part.strip()]))


def load_slice_as_model_image(image_path: str) -> Image.Image:
    image_path = image_path.replace("'", "")
    if image_path.endswith(".npy"):
        img = np.load(image_path)
        img = (img - np.min(img)) / (np.max(img) - np.min(img))
        return Image.fromarray((img * 255).astype(np.uint8)).convert("RGB")
    if image_path.endswith(".png"):
        with Image.open(image_path) as image:
            return image.convert("RGB")
    raise ValueError("all input images must be a PNG or .npy file.")


def encode_image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def prepare_and_send_to_openai_api(
    png_paths,
    prompt,
    api_url="https://api.openai.com/v1/chat/completions",
    model="gpt-4o",
):
    headers = {
        "Authorization": f"Bearer {OPENAI_KEY}",
        "Content-Type": "application/json",
    }

    message_content = [{"type": "text", "text": prompt}]
    for p in png_paths:
        b64 = encode_image_base64(p)
        message_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": message_content}],
        # "max_tokens": 1000,
        "temperature": 0.0,
    }

    # print(">>> sending msg")
    resp = requests.post(api_url, headers=headers, json=payload)

    if resp.status_code != 200:
        print("API error:", resp.status_code, resp.text)
        return None

    result = resp.json()
    return result["choices"][0]["message"]["content"]


class GPTSliceVQATool:
    def run(self, png_paths, prompt):
        if isinstance(png_paths, str):
            png_paths = [png_paths]
        for image_path in png_paths:
            if image_path.endswith(".npy"):
                img = np.load(image_path)
                img = (img - np.min(img)) / (np.max(img) - np.min(img))
                im = Image.fromarray((img * 255).astype(np.uint8))
                image_path = image_path.replace(".npy", ".png")
                im.save(image_path)
            elif not image_path.endswith(".png"):
                return {
                    "meta": None,
                    "outputs": "ERROR: all input images must be a PNG or .npy file.",
                }
        png_paths = [
            p if p.endswith(".png") else p.replace(".npy", ".png") for p in png_paths
        ]
        result = prepare_and_send_to_openai_api(png_paths=png_paths, prompt=prompt)
        return {"meta": None, "outputs": result}


class GeminiSliceVQATool:
    def __init__(self, model=None):
        api_key = os.getenv("GENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "slice_vqa_tool is configured for the Gemini backend but neither "
                "GENAI_API_KEY nor GEMINI_API_KEY is set."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("SLICE_VQA_GEMINI_MODEL", "gemini-2.5-flash")

    def run(self, png_paths, prompt):
        if isinstance(png_paths, str):
            png_paths = [png_paths]
        png_paths = [p.replace("'", "") for p in png_paths]
        for image_path in png_paths:
            if image_path.endswith(".npy"):
                img = np.load(image_path)
                img = (img - np.min(img)) / (np.max(img) - np.min(img))
                im = Image.fromarray((img * 255).astype(np.uint8))
                image_path = image_path.replace(".npy", ".png")
                im.save(image_path)
            elif not image_path.endswith(".png"):
                return {
                    "meta": None,
                    "outputs": f"ERROR: all input images must be a PNG or .npy file. Got <{image_path}>.",
                }
        png_paths = [
            p if p.endswith(".png") else p.replace(".npy", ".png") for p in png_paths
        ]
        result = self.gemini_api_call(png_paths=png_paths, prompt=prompt)
        return {"meta": None, "outputs": result}

    def gemini_api_call(self, png_paths: List[str], prompt: str) -> str:
        inputs = []
        for png_path in png_paths:
            with open(png_path, "rb") as f:
                image_bytes = f.read()
            inputs.append(
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                )
            )
        inputs.append(prompt)
        response = self.client.models.generate_content(
            model=self.model, contents=inputs
        )

        return response.text


class vLLMSliceVQATool:
    def __init__(self):
        from vllm import LLM, SamplingParams

        tensor_parallel_size = visible_gpu_count()
        self.local_model = LLM(
            # model="Qwen/Qwen3-VL-30B-A3B-Instruct",
            # google/medgemma-1.5-4b-it
            model="google/gemma-3-27b-it",  # "Qwen/Qwen3-VL-32B-Instruct-FP8", google/gemma-3-27b-it "OpenGVLab/InternVL2_5-4B"
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=8192,
            gpu_memory_utilization=0.8,
            # enforce_eager=True,
            # disable_custom_all_reduce=True,
            max_num_seqs=4,  # 4 works
            trust_remote_code=True,
        )
        self.sampling_params = SamplingParams(temperature=0.00, max_tokens=6000)

    def run_alternative(self, png_paths: List[str], prompt: str) -> dict:
        if isinstance(png_paths, str):
            png_paths = [png_paths]
        content = []

        instruction = "You are a clinical expert analyzing a several chest CT slices. Please review the slices provided below carefully."
        content.append({"type": "text", "text": instruction})

        for i, image_path in enumerate(png_paths, 1):
            content.append({"type": "text", "text": f"SLICE {i}"})
            image_path = image_path.replace("'", "")
            if image_path.endswith(".npy"):
                content.append(
                    {
                        "type": "image_pil",
                        "image_pil": load_slice_as_model_image(image_path),
                    }
                )
            elif image_path.endswith(".png"):
                content.append(
                    {
                        "type": "image_pil",
                        "image_pil": load_slice_as_model_image(image_path),
                    }
                )
            elif image_path.endswith(".nii") or image_path.endswith(".nii.gz"):
                return {
                    "meta": None,
                    "outputs": "ERROR: CT volumes in NIfTI format are not supported. Select slices first.",
                }
            else:
                return {
                    "meta": None,
                    "outputs": "ERROR: all input images must be a PNG or .npy file.",
                }

        content.append({"type": "text", "text": prompt})
        content.append(
            {
                "type": "text",
                "text": "Your response should be concise and focus on the main findings, ideally one paragraph only. Do NOT add disclaimer statements.",
            }
        )
        with torch.no_grad():
            outputs = self.local_model.chat(
                [{"role": "user", "content": content}],
                sampling_params=self.sampling_params,
            )
        result = outputs[0].outputs[0].text
        return {"meta": None, "outputs": result}


class MedGemmaSliceVQATool:
    """Local MedGemma-4B (4-bit) backend for slice VQA.

    Same ``run(png_paths, prompt)`` interface as ``GeminiSliceVQATool`` so the tool
    surface (``slice_vqa_tool``) is unchanged. MedGemma is gated on HF; the process
    must have HF_TOKEN set to download the weights.
    """

    def __init__(self, model_id="google/medgemma-4b-it", device="cuda:0"):
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        self.device = device
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            torch_dtype=torch.float16,
            device_map=device,
            low_cpu_mem_usage=True,
        )
        self.model.eval()

    def run(self, png_paths: List[str], prompt: str) -> dict:
        if isinstance(png_paths, str):
            png_paths = [png_paths]
        try:
            images = [load_slice_as_model_image(p) for p in png_paths]
        except ValueError as exc:
            return {"meta": None, "outputs": f"ERROR: {exc}"}

        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are an expert radiologist analyzing chest CT slices.",
                    }
                ],
            },
            {"role": "user", "content": content},
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = self.model.generate(
                **inputs, max_new_tokens=512, do_sample=False
            )
        answer = self.processor.decode(
            generation[0][input_len:], skip_special_tokens=True
        ).strip()
        return {"meta": None, "outputs": answer}


class ClaudeSliceVQATool:
    """Claude API backend for slice VQA (used by the verify-first pipeline for C1-C3).

    Sends PNG slices as base64 to the Anthropic messages API.
    Requires CLAUDE_API_KEY environment variable.
    Optionally override model with SLICE_VQA_CLAUDE_MODEL (default: claude-sonnet-4-6).
    """

    def __init__(self) -> None:
        api_key = os.getenv("CLAUDE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "slice_vqa_tool Claude backend requires CLAUDE_API_KEY to be set."
            )
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = os.getenv("SLICE_VQA_CLAUDE_MODEL", "claude-sonnet-4-6")

    def run(self, png_paths: List[str], prompt: str) -> dict:
        if isinstance(png_paths, str):
            png_paths = [png_paths]
        png_paths = [p.replace("'", "") for p in png_paths]

        content = []
        for path in png_paths:
            if path.endswith(".npy"):
                img = np.load(path)
                img = (img - np.min(img)) / (np.max(img) - np.min(img))
                pil = Image.fromarray((img * 255).astype(np.uint8)).convert("RGB")
                path = path.replace(".npy", ".png")
                pil.save(path)
            elif not path.endswith(".png"):
                return {"meta": None, "outputs": f"ERROR: unsupported file type: {path}"}
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            })
        content.append({"type": "text", "text": prompt})

        response = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(
            getattr(block, "text", "") for block in response.content
            if getattr(block, "type", None) == "text"
        )
        return {"meta": None, "outputs": text}


if __name__ == "__main__":
    from fastmcp import FastMCP
    from tool_configs import args_tools

    args = args_tools()

    mcp = FastMCP("see", stateless_http=False)

    # Backend selection. Default to the local MedGemma-4B (4-bit) backend.
    # SLICE_VQA_BACKEND=gemini   → Gemini API (no GPU needed)
    # SLICE_VQA_BACKEND=claude   → Claude API (verify-first pipeline, C1-C3)
    # SLICE_VQA_BACKEND=vllm     → local Gemma vLLM server
    # (default)                  → MedGemma-4B local
    backend = os.getenv("SLICE_VQA_BACKEND", "medgemma").lower()
    if backend == "vllm":
        slice_vqa_tool_instance = vLLMSliceVQATool()

        @mcp.tool()
        async def slice_vqa_tool(image_paths: List[str], question: str) -> dict:
            return slice_vqa_tool_instance.run_alternative(
                png_paths=image_paths, prompt=question
            )
    elif backend == "medgemma":
        medgemma_instance = MedGemmaSliceVQATool()

        @mcp.tool()
        async def slice_vqa_tool(image_paths: List[str], question: str) -> dict:
            return medgemma_instance.run(png_paths=image_paths, prompt=question)
    elif backend == "claude":
        claude_instance = ClaudeSliceVQATool()

        @mcp.tool()
        async def slice_vqa_tool(image_paths: List[str], question: str) -> dict:
            return claude_instance.run(png_paths=image_paths, prompt=question)
    else:
        gemini_instance = GeminiSliceVQATool()

        @mcp.tool()
        async def slice_vqa_tool(image_paths: List[str], question: str) -> dict:
            return gemini_instance.run(png_paths=image_paths, prompt=question)

    mcp.run(transport="http", host=args.host, port=args.port)
