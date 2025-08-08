import marimo

__generated_with = "0.13.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    # --- Model name for PixArt-XL ---
    model_name_text = mo.ui.text(value="PixArt-alpha/PixArt-XL-2-1024-MS", label="Model Name")
    # Repo name is still relevant if you want to push results to Hugging Face
    repo_name_text = mo.ui.text(value="your_huggingface_username/your_finetuned_pixart", label="Output Repo Name (Optional for Hugging Face Hub)")
    # --- UPDATED: Dataset file now explicitly points to a local parquet ---
    dataset_text = mo.ui.text(value="D:\\Projects\\Fine Tuning\\train.parquet", label="Dataset Parquet File (Local Path)")
    # This is the base directory where images referenced in the parquet file are located
    images_directory_text = mo.ui.text(value="D:\\Projects\\Fine Tuning\\images", label="Base Images Directory (Local Path)")
    hf_api_key_text = mo.ui.text(kind="password", label="Hugging Face API Key (Optional for private models/uploading)")
    button = mo.ui.run_button(label="Train Model")
    mo.vstack([
        model_name_text,
        repo_name_text,
        dataset_text,
        images_directory_text,
        hf_api_key_text,
        button
    ])
    return (
        button,
        dataset_text,
        hf_api_key_text,
        images_directory_text,
        mo,
        model_name_text,
        repo_name_text,
    )


@app.cell
def _(
    button,
    dataset_text,
    hf_api_key_text,
    images_directory_text,
    mo,
    model_name_text,
    repo_name_text,
    train,
):
    mo.stop(not button.value)

    train(
        model_name_text.value,
        repo_name_text.value,
        dataset_text.value,
        images_directory_text.value,
        hf_api_key_text.value
    )
    return


@app.cell
def _(app, mo):
    if mo.app_meta().mode == "script":
        app()
    return


@app.cell
def _(
    DataLoader,
    LocalParquetImageDataset, # Renamed dataset class
    DPMSolverMultistepScheduler,
    F,
    LlamaTokenizer,
    AutoencoderKL,
    PixArtAlphaTransformer2DModel,
    bnb,
    datetime,
    flush_memory,
    generate_samples,
    json,
    load_models,
    os,
    rearrange,
    torch,
    write_and_save_results,
):
    import typer
    import time
    from huggingface_hub import login as hf_login, HfApi

    app = typer.Typer()

    @app.command()
    def train(model_name, repo_name, dataset_file, images_directory, hf_api_key):
        if hf_api_key:
            hf_login(token=hf_api_key)
        else:
            print("Hugging Face API Key not provided. Cannot download private models or upload results.")

        dtype = torch.bfloat16
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lora_rank = 16
        lora_alpha = 16
        models = load_models(model_name, lora_rank, lora_alpha, device=device, dtype=dtype)

        config = {
            "trigger_phrase": "a pixart style image of",
            "dataset_path": dataset_file, # Path to the parquet file
            "images_base_path": images_directory, # Base directory for images
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "steps": 2000,
            "learning_rate": 1e-4,
            "optimizer": "adamw8bit",
            "noise_scheduler": "dpm_solver",

            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,

            "save_every": 200,
            "sample_every": 200,
            "max_step_saves": 4,
            "save_dtype": "float16",

            "sample_width": 1024,
            "sample_height": 1024,
            "guidance_scale": 4.5,
            "sample_steps": 25,
            "sample_prompts": [
                "[trigger] a cat wearing sunglasses",
                "[trigger] a futuristic city at sunset",
                "[trigger] a spaceship landing on Mars",
                "[trigger] a vibrant watercolor painting of flowers",
                "[trigger] a cozy cabin in a snowy forest",
                "[trigger] a fantastical creature with glowing eyes",
            ]
        }

        # --- UPDATED: Use LocalParquetImageDataset ---
        dataset = LocalParquetImageDataset(
            config["dataset_path"],
            config["images_base_path"],
            trigger_phrase=config["trigger_phrase"]
        )

        dataloader = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )

        (transformer, vae, t5_encoder, t5_tokenizer) = models

        transformer.train()

        print("Loading Noise Scheduler")
        noise_scheduler = DPMSolverMultistepScheduler.from_pretrained(
            model_name,
            subfolder="scheduler",
            torch_dtype=dtype
        )
        print(f"Scheduler config loaded.")

        print("Setting up optimizer")
        optimizer = bnb.optim.AdamW8bit(
            transformer.parameters(),
            lr=config["learning_rate"],
            betas=(0.9, 0.999),
            weight_decay=0.01,
            eps=1e-8
        )

        lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

        hf_api = None
        if hf_api_key and repo_name and repo_name != "your_huggingface_username/your_finetuned_pixart":
            hf_api = HfApi(token=hf_api_key)
            print(f"HuggingFace API initialized. Model will be pushed to {repo_name} (if it exists or is created).")
        else:
            print("Not pushing to Hugging Face Hub (no API key or default repo name).")

        experiment_prefix = f"fine-tune-pixart"
        branch_name = f"{experiment_prefix}-{config['lora_rank']}-{config['lora_alpha']}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        print(f"Experiment name/Output folder: {branch_name}")

        output_dir = os.path.join("output", branch_name)
        os.makedirs(output_dir, exist_ok=True)

        config_file = os.path.join(output_dir, 'training_config.json')
        with open(config_file, 'w') as f:
            f.write(json.dumps(config, indent=2))

        global_step = 0
        training_logs = []
        image_logs = []
        readme_lines = []

        readme_lines.append(f"# PixArt-XL Fine-Tune\n\n")
        readme_lines.append(f"Automatically generated during training `{model_name}` and saving to local folder `{branch_name}`.\n\nBelow are some samples from the training run\n\n")

        while global_step < config["steps"]:
            for batch in dataloader:
                if global_step >= config["steps"]:
                    break

                with torch.amp.autocast('cuda', dtype=dtype):
                    images = batch['image'].to(device, dtype=dtype)
                    latents = vae.encode(images).latent_dist.sample()
                    scaling_factor = vae.config.scaling_factor
                    latents = latents * scaling_factor

                    t5_inputs = t5_tokenizer(
                        batch['caption'],
                        max_length=t5_tokenizer.model_max_length,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt"
                    )

                    encoder_hidden_states = t5_encoder(
                        input_ids=t5_inputs.input_ids.to(device),
                        attention_mask=t5_inputs.attention_mask.to(device),
                    )[0]

                    noise = torch.randn_like(latents)

                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device,
                        dtype=torch.long
                    )

                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    target = noise

                    model_pred = transformer(
                        hidden_states=noisy_latents,
                        timestep=timesteps,
                        encoder_hidden_states=encoder_hidden_states,
                        return_dict=False
                    )[0]

                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1.0)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                    t_log = {
                        "step": global_step,
                        "loss": loss.item(),
                        "lr": optimizer.param_groups[0]["lr"],
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                    training_logs.append(t_log)
                    print(t_log)

                    if global_step % config["sample_every"] == 0:
                        image_paths = generate_samples(
                            config, transformer, vae, t5_encoder, t5_tokenizer,
                            noise_scheduler,
                            config["sample_prompts"],
                            output_dir, global_step, device, dtype, model_name
                        )
                        readme_lines.append(f"## Sample Images {global_step}\n\n")
                        for image_path in image_paths:
                            image_logs.append({
                                "step": global_step,
                                "image": image_path,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            })
                            readme_lines.append(f'![Sample {os.path.basename(image_path)}]({os.path.relpath(image_path, output_dir)})\n')

                        with open(os.path.join(output_dir, "README.md"), "w") as f:
                            for line in readme_lines:
                                f.write(line + "\n")

                    if global_step % config["save_every"] == 0:
                        save_path = f"pixart_lora_step_{global_step}.safetensors"
                        write_and_save_results(transformer, output_dir, save_path, training_logs, image_logs)

                        if hf_api:
                            try:
                                print(f"Pushing checkpoint to Hugging Face Hub: {repo_name}")
                                hf_api.upload_folder(
                                    folder_path=output_dir,
                                    repo_id=repo_name,
                                    commit_message=f"Fine-tune PixArt-XL checkpoint at step {global_step}",
                                    repo_type="model",
                                    revision=branch_name
                                )
                                print("✅ Uploaded checkpoint to Hugging Face Hub")
                            except Exception as upload_e:
                                print(f"😢 Could not upload to Hugging Face Hub: {upload_e}")

                    global_step += 1
                    flush_memory()

        final_save_path = "pixart_lora_final.safetensors"
        write_and_save_results(transformer, output_dir, final_save_path, training_logs, image_logs)

        if hf_api:
            try:
                print(f"Pushing final model to Hugging Face Hub: {repo_name}")
                hf_api.upload_folder(
                    folder_path=output_dir,
                    repo_id=repo_name,
                    commit_message=f"Final fine-tuned PixArt-XL model",
                    repo_type="model",
                    revision="main"
                )
                print("✅ Uploaded final model to Hugging Face Hub")
            except Exception as upload_e:
                print(f"😢 Could not upload final model to Hugging Face Hub: {upload_e}")

        print("Training completed!")
    return app, train


@app.cell
def _(
    AutoencoderKL,
    DiffusionPipeline,
    LlamaTokenizer,
    PixArtAlphaTransformer2DModel,
    flush_memory,
    os,
    torch,
):
    @torch.no_grad()
    def generate_samples(config, transformer, vae, text_encoder, tokenizer,
                        scheduler, prompts, output_dir, step, device, dtype, model_name):
        transformer.eval()

        sample_dtype = dtype

        vae = vae.to(device=device, dtype=sample_dtype)
        text_encoder = text_encoder.to(device=device, dtype=sample_dtype)

        pipeline = DiffusionPipeline.from_pretrained(
            model_name,
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            torch_dtype=sample_dtype,
            revision="fp16" if sample_dtype == torch.float16 else None
        )
        pipeline = pipeline.to(device=device)
        pipeline.enable_xformers_memory_efficient_attention()

        image_paths = []
        try:
            for i, prompt in enumerate(prompts):
                if "[trigger]" in prompt and config["trigger_phrase"]:
                    prompt = prompt.replace("[trigger]", config["trigger_phrase"])
                elif config["trigger_phrase"] and config["trigger_phrase"] not in prompt:
                    prompt = f"{config['trigger_phrase']} {prompt}"

                print(f"Generating sample for: {prompt}")
                image = pipeline(
                    prompt=prompt,
                    width=config["sample_width"],
                    height=config["sample_height"],
                    num_inference_steps=config["sample_steps"],
                    guidance_scale=config["guidance_scale"],
                    generator=torch.Generator(device=device).manual_seed(42 + i),
                ).images[0]

                sample_dir = os.path.join(output_dir, "samples")
                os.makedirs(sample_dir, exist_ok=True)

                prompt_prefix = "_".join(prompt.split(" ")[:8]).replace("/", "_").replace("\\", "_")
                sample_path = os.path.join(sample_dir, f"step_{step}_sample_{i}_{prompt_prefix}.png")
                image.save(sample_path)

                print(f"Saved sample: {sample_path}")

                image_paths.append(sample_path)

        except Exception as e:
            print(f"Error generating samples: {e}")
            import traceback
            print(f"Full traceback: {traceback.format_exc()}")

        finally:
            transformer.train()

            vae = vae.to(device=device, dtype=dtype)
            text_encoder = text_encoder.to(device=device, dtype=dtype)

            flush_memory()

        return image_paths

    return (generate_samples,)


@app.cell
def _(gc, torch):
    def flush_memory():
        """Flush GPU memory"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return (flush_memory,)


@app.cell
def _(json, os, save_lora_weights):
    def write_and_save_results(transformer, output_dir, lora_name, training_logs, image_logs):
        try:
            final_save_path = os.path.join(output_dir, lora_name)
            save_lora_weights(transformer, final_save_path)

            training_logs_file = os.path.join(output_dir, "training_logs.jsonl")
            with open(training_logs_file, "w") as f:
                for log in training_logs:
                    f.write(json.dumps(log) + "\n")

            image_logs_file = os.path.join(output_dir, "image_logs.jsonl")
            with open(image_logs_file, "w") as f:
                for log in image_logs:
                    f.write(json.dumps(log) + "\n")

            print(f"✅ Saved checkpoint and logs locally to {output_dir}")
        except Exception as exc:
            print(f"😢 Could not save weights/logs: {exc}")

    return (write_and_save_results,)


@app.cell
def _(Dataset, Image, os, pd, random, transforms):
    class LocalParquetImageDataset(Dataset):
        """Dataset for loading images and captions from a local parquet file."""

        def __init__(self, parquet_file_path, images_base_directory, resolutions=[512, 768, 1024], trigger_phrase=None):
            self.parquet_file_path = parquet_file_path
            self.images_base_directory = images_base_directory
            self.resolutions = resolutions
            self.trigger_phrase = trigger_phrase
            self.data = []

            if not os.path.exists(self.parquet_file_path):
                raise FileNotFoundError(f"Parquet file not found: {self.parquet_file_path}")

            if not os.path.exists(self.images_base_directory):
                raise FileNotFoundError(f"Images base directory not found: {self.images_base_directory}")

            # Load the dataset from the parquet file
            try:
                df = pd.read_parquet(self.parquet_file_path)
            except Exception as e:
                raise ValueError(f"Could not read parquet file {self.parquet_file_path}: {e}")

            # Assuming the parquet file has 'image' (relative path) and 'caption' columns
            if 'image' not in df.columns or 'caption' not in df.columns:
                raise ValueError("Parquet file must contain 'image' and 'caption' columns.")

            for index, row in df.iterrows():
                relative_image_path = row['image'] # This should be like 'my_images/image1.jpg' or 'image1.jpg'
                full_image_path = os.path.join(self.images_base_directory, relative_image_path)
                caption = row['caption']

                if os.path.exists(full_image_path):
                    self.data.append({'image_path': full_image_path, 'caption': caption})
                else:
                    print(f"Warning: Image file not found: {full_image_path} (referenced in parquet). Skipping.")

            # Setup transforms
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])

            print(f"Found {len(self.data)} valid image-caption pairs in {self.parquet_file_path}")

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            entry = self.data[idx]
            image_path = entry['image_path']
            caption = entry['caption']
            image = Image.open(image_path).convert('RGB')

            if self.trigger_phrase and self.trigger_phrase not in caption:
                caption = f"{self.trigger_phrase} {caption}" if caption else self.trigger_phrase

            # Random resolution for multi-aspect training
            target_res_tuple = random.choice(self.resolutions)
            if isinstance(target_res_tuple, int):
                target_width, target_height = target_res_tuple, target_res_tuple
            else:
                target_width, target_height = target_res_tuple

            # Resize image maintaining aspect ratio and then pad/crop to target resolution
            width, height = image.size
            if width / height > target_width / target_height: # Image is wider than target ratio
                new_height = target_height
                new_width = int(target_height * width / height)
            else: # Image is taller than target ratio
                new_width = target_width
                new_height = int(target_width * height / width)

            image = image.resize((new_width, new_height), Image.LANCZOS)

            # Center crop or pad
            top = (new_height - target_height) // 2
            left = (new_width - target_width) // 2
            image = transforms.functional.crop(image, top, left, target_height, target_width)

            # Ensure dimensions are divisible by 8 (common for VAE)
            target_width = (target_width // 8) * 8
            target_height = (target_height // 8) * 8
            image = image.resize((target_width, target_height), Image.LANCZOS)

            image = self.transform(image)

            return {
                'image': image,
                'caption': caption,
                'width': target_width,
                'height': target_height
            }
    return (LocalParquetImageDataset,)


@app.cell
def _(
    AutoencoderKL,
    LlamaTokenizer,
    PixArtAlphaTransformer2DModel,
    T5EncoderModel,
    LoraConfig,
    get_peft_model,
    torch,
):
    def load_models(model_name, lora_rank=16, lora_alpha=16, dtype=torch.bfloat16, device="cuda"):
        device = torch.device(device)

        print("Loading PixArtAlphaTransformer2DModel")
        transformer = PixArtAlphaTransformer2DModel.from_pretrained(
            model_name,
            subfolder="transformer",
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        transformer.enable_gradient_checkpointing()

        print("Applying LoRA to PixArtAlphaTransformer2DModel")
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=0.0,
            bias="none",
        )
        transformer = get_peft_model(transformer, lora_config)
        transformer.print_trainable_parameters()

        print("Loading AutoencoderKL (VAE)")
        vae = AutoencoderKL.from_pretrained(
            model_name,
            subfolder="vae",
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        vae.eval()

        print("Loading T5EncoderModel")
        text_encoder = T5EncoderModel.from_pretrained(
            model_name,
            subfolder="text_encoder",
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        text_encoder.eval()

        print("Loading T5 Tokenizer (LlamaTokenizer)")
        tokenizer = LlamaTokenizer.from_pretrained(
            model_name,
            subfolder="tokenizer"
        )

        print("Moving models to GPU")
        transformer = transformer.to(device)
        vae = vae.to(device)
        text_encoder = text_encoder.to(device)

        return (transformer, vae, text_encoder, tokenizer)
    return (load_models,)


@app.cell
def _():
    # Generic libs
    import os
    import math
    import random
    import gc
    import json
    from pathlib import Path
    from datetime import datetime
    from tqdm import tqdm

    # Data types and utils
    import torch
    import torch.nn.functional as F

    # To load the datasets
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    import numpy as np
    import pandas as pd # Important for parquet

    # Loading Models
    from diffusers import (
        PixArtAlphaTransformer2DModel,
        DPMSolverMultistepScheduler,
        AutoencoderKL,
        DiffusionPipeline
    )
    from transformers import T5EncoderModel, LlamaTokenizer
    from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict
    from einops import rearrange, repeat
    import bitsandbytes as bnb

    # Saving Data to Disk
    from safetensors.torch import save_file
    from PIL import Image

    return (
        AutoencoderKL,
        DataLoader,
        Dataset,
        DPMSolverMultistepScheduler,
        DiffusionPipeline,
        F,
        Image,
        LlamaTokenizer,
        LoraConfig,
        PixArtAlphaTransformer2DModel,
        T5EncoderModel,
        bnb,
        datetime,
        gc,
        get_peft_model,
        json,
        np, # Added numpy
        os,
        pd,
        random,
        rearrange,
        save_file, # Added save_file to the global return
        torch,
        transforms,
        tqdm, # Added tqdm
    )


@app.cell
def _(get_peft_model_state_dict, save_file, torch):
    def save_lora_weights(transformer, path):
        lora_state_dict = get_peft_model_state_dict(transformer)
        for key in lora_state_dict:
            if lora_state_dict[key].dtype == torch.bfloat16:
                lora_state_dict[key] = lora_state_dict[key].to(torch.float16)
        save_file(lora_state_dict, path)
        print(f"Saved LoRA weights to {path}")

    return save_lora_weights,

if __name__ == "__main__":
    app.run()
    