"""
Step 2: Fine-tune Whisper-small on JoshTalks Hindi dataset
and evaluate both pretrained baseline and fine-tuned model on FLEURS Hindi test set.
"""

import os
import torch
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from datasets import load_dataset, load_from_disk, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate

import warnings
warnings.filterwarnings("ignore")

# ========== Configuration ==========
MODEL_NAME = "openai/whisper-small"
OUTPUT_DIR = "d:/josh_talks/whisper-small-hindi-finetuned"
DATA_DIR = Path("d:/josh_talks/data")
PROCESSED_DATASET = str(DATA_DIR / "processed" / "josh_talks_hindi")

# Training hyperparameters (optimized for 8GB VRAM)
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 16
LEARNING_RATE = 1e-5
WARMUP_STEPS = 100
MAX_STEPS = 2000
EVAL_STEPS = 200
SAVE_STEPS = 200
FP16 = True
MAX_INPUT_LENGTH = 30.0  # seconds


def load_whisper_components():
    """Load Whisper feature extractor, tokenizer, processor, and model."""
    print("🔧 Loading Whisper components...")
    
    feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
    tokenizer = WhisperTokenizer.from_pretrained(MODEL_NAME, language="Hindi", task="transcribe")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language="Hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    
    # Set forced decoder IDs for Hindi transcription
    model.generation_config.language = "hindi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    
    print(f"  Model parameters: {model.num_parameters() / 1e6:.1f}M")
    
    return feature_extractor, tokenizer, processor, model


def prepare_dataset(batch, processor):
    """Process a single example for training."""
    audio = batch["audio"]
    
    # Compute log-mel spectrogram
    batch["input_features"] = processor.feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    
    # Encode target text
    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    
    return batch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom data collator for Whisper fine-tuning."""
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Get labels and pad them
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 for loss computation
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present at start
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def compute_metrics(pred, tokenizer, metric):
    """Compute WER metric."""
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    
    # Replace -100 with pad token id
    label_ids[label_ids == -100] = tokenizer.pad_token_id
    
    # Decode predictions and references
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
    wer = 100 * metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


def evaluate_on_fleurs(model, processor, device="cuda"):
    """Evaluate model on FLEURS Hindi test set."""
    print("\n📊 Loading FLEURS Hindi test set...")
    fleurs = load_dataset("google/fleurs", "hi_in", split="test", trust_remote_code=True)
    fleurs = fleurs.cast_column("audio", Audio(sampling_rate=16000))
    
    metric = evaluate.load("wer")
    
    model.eval()
    model = model.to(device)
    
    all_predictions = []
    all_references = []
    
    print(f"  Evaluating {len(fleurs)} examples...")
    
    from tqdm import tqdm
    
    for i in tqdm(range(len(fleurs)), desc="Evaluating"):
        example = fleurs[i]
        audio = example["audio"]
        reference = example["transcription"]
        
        input_features = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt"
        ).input_features.to(device)
        
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                language="hindi",
                task="transcribe",
                max_new_tokens=225,
            )
        
        prediction = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        all_predictions.append(prediction)
        all_references.append(reference)
    
    wer = 100 * metric.compute(predictions=all_predictions, references=all_references)
    
    return wer, all_predictions, all_references


def main():
    print("=" * 70)
    print("  Whisper-small Hindi Fine-tuning Pipeline")
    print("=" * 70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Load components
    feature_extractor, tokenizer, processor, model = load_whisper_components()
    
    # ========== Evaluate Pretrained Baseline on FLEURS ==========
    print("\n" + "=" * 50)
    print("  STEP 1: Evaluate Pretrained Baseline on FLEURS")
    print("=" * 50)
    
    baseline_cache = DATA_DIR / "baseline_predictions.json"
    baseline_wer_cache = DATA_DIR / "baseline_wer.json"
    
    if baseline_cache.exists() and baseline_wer_cache.exists():
        print("  ⏩ Loading cached baseline results...")
        with open(str(baseline_wer_cache), 'r') as f:
            cached = json.load(f)
        baseline_wer = cached["wer"]
        with open(str(baseline_cache), 'r', encoding='utf-8') as f:
            baseline_detail = json.load(f)
        baseline_refs = [d["reference"] for d in baseline_detail]
        baseline_preds = [d["prediction"] for d in baseline_detail]
    else:
        baseline_wer, baseline_preds, baseline_refs = evaluate_on_fleurs(model, processor, device)
        
        # Save predictions for error analysis
        baseline_detail = []
        for i in range(len(baseline_refs)):
            baseline_detail.append({
                "idx": i,
                "reference": baseline_refs[i],
                "prediction": baseline_preds[i],
            })
        
        with open(str(baseline_cache), "w", encoding="utf-8") as f:
            json.dump(baseline_detail, f, indent=2, ensure_ascii=False)
        
        with open(str(baseline_wer_cache), "w") as f:
            json.dump({"wer": baseline_wer, "num_examples": len(baseline_refs)}, f, indent=2)
    
    print(f"\n🎯 Pretrained Whisper-small WER on FLEURS Hindi: {baseline_wer:.2f}%")
    
    # ========== Fine-tune on JoshTalks Data ==========
    print("\n" + "=" * 50)
    print("  STEP 2: Fine-tune on JoshTalks Hindi Dataset")
    print("=" * 50)
    
    # Load preprocessed dataset
    print("\n📂 Loading preprocessed dataset...")
    dataset = load_from_disk(PROCESSED_DATASET)
    print(f"  Train: {len(dataset['train'])} samples")
    print(f"  Validation: {len(dataset['validation'])} samples")
    
    # Prepare dataset for training
    print("\n⚙️ Preparing dataset features...")
    dataset = dataset.map(
        lambda batch: prepare_dataset(batch, processor),
        remove_columns=dataset.column_names["train"],
        num_proc=1,
    )
    
    # Data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    
    # Metric
    wer_metric = evaluate.load("wer")
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        fp16=FP16,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        per_device_eval_batch_size=BATCH_SIZE,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        report_to=["none"],
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    
    # Reload model fresh for training
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.generation_config.language = "hindi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    
    # Trainer
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, tokenizer, wer_metric),
        processing_class=processor.feature_extractor,
    )
    
    print("\n🚀 Starting fine-tuning...")
    trainer.train()
    
    # Save final model
    print("\n💾 Saving fine-tuned model...")
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    
    # ========== Evaluate Fine-tuned Model on FLEURS ==========
    print("\n" + "=" * 50)
    print("  STEP 3: Evaluate Fine-tuned Model on FLEURS")
    print("=" * 50)
    
    finetuned_wer, finetuned_preds, finetuned_refs = evaluate_on_fleurs(model, processor, device)
    print(f"\n🎯 Fine-tuned Whisper-small WER on FLEURS Hindi: {finetuned_wer:.2f}%")
    
    # Save fine-tuned predictions
    finetuned_detail = []
    for i in range(len(finetuned_refs)):
        finetuned_detail.append({
            "idx": i,
            "reference": finetuned_refs[i],
            "prediction": finetuned_preds[i],
        })
    
    with open(str(DATA_DIR / "finetuned_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(finetuned_detail, f, indent=2, ensure_ascii=False)
    
    # ========== WER Comparison Table ==========
    print("\n" + "=" * 60)
    print("  WER COMPARISON TABLE")
    print("=" * 60)
    print(f"{'Model':<40} {'WER (%)':<10}")
    print("-" * 50)
    print(f"{'Whisper-small (pretrained)':<40} {baseline_wer:<10.2f}")
    print(f"{'Whisper-small (fine-tuned JoshTalks)':<40} {finetuned_wer:<10.2f}")
    print("-" * 50)
    improvement = baseline_wer - finetuned_wer
    print(f"{'Improvement':<40} {improvement:<10.2f}")
    print("=" * 60)
    
    # Save final results
    results = {
        "baseline_wer": baseline_wer,
        "finetuned_wer": finetuned_wer,
        "improvement": improvement,
        "training_config": {
            "model": MODEL_NAME,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "effective_batch_size": BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": WARMUP_STEPS,
            "max_steps": MAX_STEPS,
            "fp16": FP16,
        }
    }
    
    with open(str(DATA_DIR / "wer_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    
    print("\n✅ Fine-tuning and evaluation complete!")


if __name__ == "__main__":
    main()
