# Vision Language Model Fine-Tuning with QLoRA for Document-to-Markdown Generation

Parameter-efficient fine-tuning of Qwen2-VL-2B-Instruct to convert document page images into structured Markdown, built for Generative AI (AI4009), FAST-NUCES, Spring 2026.

## Overview

Fine-tunes the pretrained Qwen2-VL-2B-Instruct vision-language model using QLoRA (4-bit quantization + low-rank adapters) on the Nougat document dataset, adapting a general-purpose VLM to a specific document-understanding task without full fine-tuning.

## Method

- **Base model:** Qwen2-VL-2B-Instruct, loaded in 4-bit quantized form, base weights frozen
- **Fine-tuning:** LoRA adapters, rank 16, alpha 32, trained via Hugging Face Transformers + PEFT
- **Trainable parameters:** 18.46M out of 2.23B total (0.83%)
- **Dataset:** Nougat training dataset, 14,175 image-Markdown pairs, 80/20 train/validation split, converted to ChatML format
- **Training:** 3 epochs (main run), mixed precision, gradient accumulation

## Results

- Fine-tuned model consistently outperforms the zero-shot baseline on ROUGE metrics across the validation set.
- Tested on both training-set images and entirely unseen document images, with side-by-side comparison of ground-truth vs. generated Markdown.
- Gradio app: upload a document image, generate Markdown, view side-by-side comparison.

## Bonus Experiments

- **2 vs. 5 epochs:** validation loss 5.1289 (2 epochs) vs. 5.0967 (5 epochs); diminishing returns past a few epochs on this dataset size.
- **Prompt style comparison:** standard vs. detailed vs. minimal prompts, more detailed prompts extract more complete structure from complex pages.
- **Zero-shot vs. fine-tuned:** quantified ROUGE improvement from fine-tuning.

## Stack

PyTorch, Hugging Face Transformers, PEFT (LoRA), bitsandbytes (4-bit quantization), Qwen2-VL-2B-Instruct, Gradio, trained on a T4 GPU.

## Course Context

Generative AI (AI4009), FAST National University of Computer and Emerging Sciences, Spring 2026, Assignment 5.
