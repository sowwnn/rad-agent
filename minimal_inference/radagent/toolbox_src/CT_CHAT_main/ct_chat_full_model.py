from pathlib import Path
from collections import OrderedDict
import os
import sys
import time
import nibabel as nib

import torch
import torch.nn as nn

sys.path.append(Path(__file__).parent.as_posix())
from transformer_maskgit import CTViT
from llava.constants import IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.mm_utils import (
    tokenizer_image_token,
    get_model_name_from_path,
)
import numpy as np
import pandas as pd
import torch.nn.functional as F

from constants_and_path_utils import CT_CHAT_MODELS, CT_RATE_ROOT


def resize_array(array, current_spacing, target_spacing):
    """
    Resize the array to match the target spacing.

    Args:
    array (torch.Tensor): Input array to be resized.
    current_spacing (tuple): Current voxel spacing (z_spacing, xy_spacing, xy_spacing).
    target_spacing (tuple): Target voxel spacing (target_z_spacing, target_x_spacing, target_y_spacing).

    Returns:
    np.ndarray: Resized array.
    """
    # Calculate new dimensions
    original_shape = array.shape[2:]
    scaling_factors = [
        current_spacing[i] / target_spacing[i] for i in range(len(original_shape))
    ]
    new_shape = [
        int(original_shape[i] * scaling_factors[i]) for i in range(len(original_shape))
    ]
    # Resize the array
    resized_array = (
        F.interpolate(array, size=new_shape, mode="trilinear", align_corners=False)
        .cpu()
        .numpy()
    )
    return resized_array


def nii_img_to_tensor(path):
    nii_img = nib.load(str(path))
    img_data = nii_img.get_fdata()
    spacing_xyz = np.diag(np.abs(nii_img.affine))[:3]
    xy_spacing = spacing_xyz[0]
    z_spacing = spacing_xyz[2]

    # Define the target spacing values
    target_x_spacing = 0.75
    target_y_spacing = 0.75
    target_z_spacing = 1.5

    # If not found then don't do anything
    # do_resize = False
    # if (xy_spacing is not None) or (z_spacing is not None):

    current = (z_spacing, xy_spacing, xy_spacing)
    target = (target_z_spacing, target_x_spacing, target_y_spacing)
    do_resize = True

    img_data = img_data.transpose(2, 0, 1)

    tensor = torch.tensor(img_data)
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    if do_resize:
        img_data = resize_array(tensor, current, target)
        img_data = img_data[0][0]

    # print(img_data.shape, flush=True)
    # print(img_data.shape, flush=True)
    img_data = np.transpose(img_data, (1, 2, 0))

    img_data = np.clip(img_data, -1000, 1000)
    img_data = (((img_data) / 1000)).astype(np.float32)

    tensor = torch.tensor(img_data)
    # Get the dimensions of the input tensor
    target_shape = (480, 480, 240)

    # Extract dimensions
    h, w, d = tensor.shape

    # Calculate cropping/padding values for height, width, and depth
    dh, dw, dd = target_shape
    h_start = max((h - dh) // 2, 0)
    h_end = min(h_start + dh, h)
    w_start = max((w - dw) // 2, 0)
    w_end = min(w_start + dw, w)
    d_start = max((d - dd) // 2, 0)
    d_end = min(d_start + dd, d)

    # Crop or pad the tensor
    tensor = tensor[h_start:h_end, w_start:w_end, d_start:d_end]

    pad_h_before = (dh - tensor.size(0)) // 2
    pad_h_after = dh - tensor.size(0) - pad_h_before

    pad_w_before = (dw - tensor.size(1)) // 2
    pad_w_after = dw - tensor.size(1) - pad_w_before

    pad_d_before = (dd - tensor.size(2)) // 2
    pad_d_after = dd - tensor.size(2) - pad_d_before

    tensor = torch.nn.functional.pad(
        tensor,
        (
            pad_d_before,
            pad_d_after,
            pad_w_before,
            pad_w_after,
            pad_h_before,
            pad_h_after,
        ),
        value=-1,
    )

    tensor = tensor.permute(2, 0, 1)

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return tensor.cuda()


class CTChat_full_model(nn.Module):
    def __init__(
        self, device="cuda", merge_lora_weights=True, return_base_model_only=False
    ):
        super().__init__()
        self.image_encoder = (
            CTViT(
                dim=512,
                codebook_size=8192,
                image_size=480,
                patch_size=20,
                temporal_patch_size=10,
                spatial_depth=4,
                temporal_depth=4,
                dim_head=32,
                heads=8,
            )
            .cuda()
            .eval()
        )

        self.device = device
        # train_metadata.csv was only used by the (now disabled) per-volume spacing
        # lookup in run_batch. Load it lazily so CT-Chat inference does not require the
        # full CT-RATE metadata to be present on disk.
        metadata_csv = CT_RATE_ROOT / "metadata/train_metadata.csv"
        self.df = pd.read_csv(metadata_csv) if metadata_csv.exists() else None

        # image encoder
        self.image_encoder.load(CT_CHAT_MODELS / "models/CT-CLIP-Related/encoder.pth")
        self.image_encoder = self.image_encoder.to(self.device)

        # llm
        self.conv_mode = "llama3"
        self.temperature = 0.0
        self.max_new_tokens = 512

        self.model_path = CT_CHAT_MODELS / "llava-lora-llama_3.1_8B"
        self.model_base = CT_CHAT_MODELS / "models/meta-llama/Llama-3.1-8B-Instruct"
        self.model_name = get_model_name_from_path(self.model_path)

        # Quantization toggles. On a single 24GB GPU two CT-Chat instances (ct_vqa +
        # report_generation) plus the disease classifier do not fit in bf16, so default
        # to 4-bit. Override with CT_CHAT_LOAD_4BIT / CT_CHAT_LOAD_8BIT.
        self.load_4bit = os.getenv("CT_CHAT_LOAD_4BIT", "1") == "1"
        self.load_8bit = os.getenv("CT_CHAT_LOAD_8BIT", "0") == "1"
        # PEFT cannot merge_and_unload() LoRA weights into a bitsandbytes-quantized
        # base, so keep the adapter unmerged whenever we load in 4-bit/8-bit.
        if self.load_4bit or self.load_8bit:
            merge_lora_weights = False
        self.tokenizer, self.model, self.image_processor, self.context_len = (
            load_pretrained_model(
                self.model_path,
                self.model_base,
                self.model_name,
                self.load_8bit,
                self.load_4bit,
                device=self.device,
                merge_lora_weights=merge_lora_weights,
                return_base_model_only=return_base_model_only,
            )
        )
        # Llama-3 stop tokens. generate() previously passed no eos/stopping criteria,
        # so the model ran to max_new_tokens and echoed/leaked its system prompt instead
        # of stopping at the assistant turn boundary (<|eot_id|>).
        eot_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        self._terminators = [self.tokenizer.eos_token_id]
        if eot_id is not None and eot_id != self.tokenizer.unk_token_id:
            self._terminators.append(eot_id)
        # Per-volume cache of CTViT-encoded image tokens, keyed by image_path.
        # The agent issues many VQA calls against the SAME volume; the encoder
        # output is independent of the text query, so we encode once and reuse.
        # Each entry is a [1, n_tokens, dim] fp16 tensor (~14 MB), so a tiny
        # capacity is plenty for the single-volume-at-a-time workflow.
        self._enc_cache = OrderedDict()
        self._enc_cache_max = int(os.getenv("CT_CHAT_ENC_CACHE_SIZE", "2"))

        print("#####" * 5)
        print("loading finish!")

    def run_batch(self, queries, image_paths):
        batch_size = len(queries)
        prompts = []
        image_sizes = []

        # Per successful item: its CTViT-encoded tokens ([1, n_tokens, dim] fp16).
        encoded_list = []
        # Cache misses to encode in one batched forward: (slot_in_encoded_list, path).
        to_encode = []
        raw_tensors = []
        failed_indices = []

        t_load0 = time.time()
        for i in range(batch_size):
            query = queries[i]
            image_path = image_paths[i]

            cached = self._enc_cache.get(image_path)
            if cached is None:
                try:
                    raw = nii_img_to_tensor(path=image_path).to(self.device)
                except Exception:
                    failed_indices.append(i)
                    continue
                encoded_list.append(None)
                to_encode.append((len(encoded_list) - 1, image_path))
                raw_tensors.append(raw)
            else:
                self._enc_cache.move_to_end(image_path)
                encoded_list.append(cached)

            conv = conv_templates[self.conv_mode].copy()
            conv.append_message(conv.roles[0], query)
            conv.append_message(conv.roles[1], None)
            prompts.append(conv.get_prompt())
        t_load = time.time() - t_load0

        # Encode only the cache misses, then store + reuse the encoded tokens.
        t_enc = 0.0
        if to_encode:
            raw_batch = torch.cat(raw_tensors, dim=0).to(self.device)
            t_enc0 = time.time()
            # CTViT encodes the full 3D volume; without inference_mode it retains the
            # autograd graph/activations (~several GB), which OOMs a 24GB GPU alongside
            # the fp16 LLM. Inference only, so disable grad tracking here.
            with torch.inference_mode():
                enc = self.image_encoder(raw_batch, return_encoded_tokens=True)
            enc = enc.to(dtype=torch.float16)
            t_enc = time.time() - t_enc0
            for k, (slot, path) in enumerate(to_encode):
                # clone() so the cached entry does not retain the whole batch tensor.
                tok = enc[k : k + 1].clone()
                encoded_list[slot] = tok
                self._enc_cache[path] = tok
                self._enc_cache.move_to_end(path)
            while len(self._enc_cache) > self._enc_cache_max:
                self._enc_cache.popitem(last=False)

        # [B, C, H, W]
        t_gen = 0.0
        outputs = []
        if len(encoded_list) > 0:
            images = torch.cat(encoded_list, dim=0).to(self.device)
            image_sizes = [images.shape[1:]] * images.shape[0]
            images = images.to(dtype=torch.float16)

            self.tokenizer.padding_side = "left"

            input_ids = tokenizer_image_token(
                prompts, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )

            input_ids = input_ids.to(self.model.device)
            t_gen0 = time.time()

            with torch.inference_mode():
                output_ids = self.model.generate(
                    input_ids,
                    images=images,
                    image_sizes=image_sizes,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature,
                    max_new_tokens=self.max_new_tokens,
                    eos_token_id=self._terminators,
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )

            outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            t_gen = time.time() - t_gen0

        n_miss = len(to_encode)
        n_hit = len(encoded_list) - n_miss
        print(
            f"[ct-chat] batch={batch_size} enc_hit={n_hit} enc_miss={n_miss} "
            f"load={t_load:.2f}s enc={t_enc:.2f}s gen={t_gen:.2f}s",
            flush=True,
        )

        outputs_f = []
        c = 0
        for i in range(batch_size):
            if i in failed_indices or c >= len(outputs):
                outputs_f.append("ERROR: file not found.")
            else:
                outputs_f.append(outputs[c].strip())
                c += 1
        # Return the per-inference activation cache to the GPU. PyTorch's caching
        # allocator otherwise keeps it reserved inside this process, starving the
        # CT-CLIP classifier and TotalSegmentator that share the single 24GB GPU.
        torch.cuda.empty_cache()
        return outputs_f


if __name__ == "__main__":
    # path = "/capstor/store/cscs/swissai/a135/wp3-agents/workspace/CT-RATE/dataset/train_fixed/dataset/train_fixed/train_4/train_4_a/train_4_a_1.nii.gz"
    # nii_img = nii_img_to_tensor(path)
    model = CTChat_full_model(device="cuda:1")
    print(
        model.run_batch(
            [
                "<image>\nWhat are the findings in the lung parenchyma of the Chest CT image?<long_answer>"
            ],
            [
                "/capstor/store/cscs/swissai/a135/wp3-agents/workspace/CT-RATE/dataset/train_fixed/dataset/train_fixed/train_4/train_4_a/train_4_a_1.nii.gz"
            ],
        )
    )

    print(
        model.run_batch(
            [
                "<image>\n<provided>"
                + "Please generate the CT report"
                + "<report_generation>"
            ],
            [
                "/capstor/store/cscs/swissai/a135/wp3-agents/workspace/CT-RATE/dataset/train_fixed/dataset/train_fixed/train_4/train_4_a/train_4_a_1.nii.gz"
            ],
        )
    )
