"""
Step 4: Implement fix and show before/after results.

Implements the following fixes:
1. Repetition penalty in decoding (no_repeat_ngram_size + repetition_penalty)
2. Script filtering (remove unwanted English from Hindi output) 
3. Post-processing normalization

Shows before/after comparison on error subset.
"""

import os
import json
import re
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import evaluate

DATA_DIR = Path("d:/josh_talks/data")
FINETUNED_MODEL_DIR = "d:/josh_talks/whisper-small-hindi-finetuned"
MODEL_NAME = "openai/whisper-small"


def devanagari_script_filter(text: str) -> str:
    """
    Post-processing: Remove non-Devanagari characters from output.
    Keeps Devanagari script, spaces, and Hindi numerals.
    """
    # Keep Devanagari (U+0900-U+097F), spaces, and common punctuation
    filtered = re.sub(r'[^\u0900-\u097F\s]', '', text)
    # Clean up extra spaces
    filtered = re.sub(r'\s+', ' ', filtered).strip()
    return filtered


def remove_repetitions(text: str) -> str:
    """
    Post-processing: Remove repeated phrases from output.
    Detects and removes consecutive repeated n-grams (n=2 to 5).
    """
    words = text.split()
    if len(words) < 4:
        return text
    
    # Remove consecutive repeated n-grams (longest first)
    for n in range(min(8, len(words)//2), 1, -1):
        i = 0
        new_words = []
        while i < len(words):
            if i + 2 * n <= len(words):
                chunk1 = words[i:i+n]
                chunk2 = words[i+n:i+2*n]
                if chunk1 == chunk2:
                    new_words.extend(chunk1)
                    i += 2 * n
                    # Skip additional repetitions
                    while i + n <= len(words) and words[i:i+n] == chunk1:
                        i += n
                    continue
            new_words.append(words[i])
            i += 1
        words = new_words
    
    return ' '.join(words)


def apply_post_processing(text: str) -> str:
    """Apply all post-processing fixes."""
    text = devanagari_script_filter(text)
    text = remove_repetitions(text)
    return text


def evaluate_with_fixes(model, processor, device="cuda"):
    """
    Evaluate with improved decoding parameters and post-processing.
    """
    print("\n📊 Loading FLEURS Hindi test set...")
    fleurs = load_dataset("google/fleurs", "hi_in", split="test", trust_remote_code=True)
    fleurs = fleurs.cast_column("audio", Audio(sampling_rate=16000))
    
    metric = evaluate.load("wer")
    model.eval()
    model = model.to(device)
    
    results = {
        "original": {"predictions": [], "references": []},
        "with_fixes": {"predictions": [], "references": []},
    }
    
    print(f"  Evaluating {len(fleurs)} examples with fixes...")
    
    for i in tqdm(range(len(fleurs)), desc="Evaluating with fixes"):
        example = fleurs[i]
        audio = example["audio"]
        reference = example["transcription"]
        
        input_features = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt"
        ).input_features.to(device)
        
        # Original decoding (no fixes)
        with torch.no_grad():
            original_ids = model.generate(
                input_features,
                language="hindi",
                task="transcribe",
                max_new_tokens=225,
            )
        original_pred = processor.tokenizer.batch_decode(original_ids, skip_special_tokens=True)[0]
        
        # Improved decoding with repetition penalty
        with torch.no_grad():
            fixed_ids = model.generate(
                input_features,
                language="hindi",
                task="transcribe",
                max_new_tokens=225,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )
        fixed_pred = processor.tokenizer.batch_decode(fixed_ids, skip_special_tokens=True)[0]
        
        # Apply post-processing to fixed prediction
        fixed_pred = apply_post_processing(fixed_pred)
        
        results["original"]["predictions"].append(original_pred)
        results["original"]["references"].append(reference)
        results["with_fixes"]["predictions"].append(fixed_pred)
        results["with_fixes"]["references"].append(reference)
    
    # Compute WERs
    original_wer = 100 * metric.compute(
        predictions=results["original"]["predictions"],
        references=results["original"]["references"]
    )
    fixed_wer = 100 * metric.compute(
        predictions=results["with_fixes"]["predictions"],
        references=results["with_fixes"]["references"]
    )
    
    return original_wer, fixed_wer, results


def targeted_comparison(results):
    """Show before/after on examples where fixes made a difference."""
    print("\n" + "=" * 70)
    print("  BEFORE/AFTER COMPARISON ON TARGETED ERROR EXAMPLES")
    print("=" * 70)
    
    from jiwer import wer as compute_wer_single
    
    improvements = []
    regressions = []
    
    for i in range(len(results["original"]["references"])):
        ref = results["original"]["references"][i]
        orig = results["original"]["predictions"][i]
        fixed = results["with_fixes"]["predictions"][i]
        
        if orig == fixed:
            continue
        
        try:
            orig_wer = compute_wer_single(ref, orig) if ref.strip() else 0
            fixed_wer = compute_wer_single(ref, fixed) if ref.strip() and fixed.strip() else 1
        except:
            continue
        
        delta = orig_wer - fixed_wer
        
        entry = {
            "idx": i,
            "reference": ref,
            "original_prediction": orig,
            "fixed_prediction": fixed,
            "original_wer": orig_wer,
            "fixed_wer": fixed_wer,
            "improvement": delta,
        }
        
        if delta > 0:
            improvements.append(entry)
        elif delta < 0:
            regressions.append(entry)
    
    print(f"\n  Utterances improved: {len(improvements)}")
    print(f"  Utterances regressed: {len(regressions)}")
    
    # Show top improvements
    improvements.sort(key=lambda x: -x['improvement'])
    print(f"\n  TOP IMPROVEMENTS:")
    print("-" * 70)
    
    for i, ex in enumerate(improvements[:10]):
        print(f"\n  Example {i+1} (WER: {ex['original_wer']:.2%} → {ex['fixed_wer']:.2%}, Δ={ex['improvement']:.2%}):")
        print(f"    REF:      {ex['reference'][:100]}")
        print(f"    BEFORE:   {ex['original_prediction'][:100]}")
        print(f"    AFTER:    {ex['fixed_prediction'][:100]}")
    
    if regressions:
        regressions.sort(key=lambda x: x['improvement'])
        print(f"\n\n  REGRESSIONS (top 5):")
        print("-" * 70)
        for i, ex in enumerate(regressions[:5]):
            print(f"\n  Example {i+1} (WER: {ex['original_wer']:.2%} → {ex['fixed_wer']:.2%}):")
            print(f"    REF:      {ex['reference'][:100]}")
            print(f"    BEFORE:   {ex['original_prediction'][:100]}")
            print(f"    AFTER:    {ex['fixed_prediction'][:100]}")
    
    return improvements, regressions


def main():
    print("=" * 70)
    print("  Fix Implementation & Before/After Results")
    print("=" * 70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    
    # Try to load fine-tuned model, fall back to pretrained
    model_path = FINETUNED_MODEL_DIR if os.path.exists(FINETUNED_MODEL_DIR) else MODEL_NAME
    print(f"  Loading model: {model_path}")
    
    processor = WhisperProcessor.from_pretrained(model_path if os.path.exists(os.path.join(model_path, "preprocessor_config.json")) else MODEL_NAME, language="Hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    model.generation_config.language = "hindi"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    
    # Evaluate with fixes
    original_wer, fixed_wer, results = evaluate_with_fixes(model, processor, device)
    
    print("\n" + "=" * 60)
    print("  FIX RESULTS COMPARISON")
    print("=" * 60)
    print(f"  {'Configuration':<45} {'WER (%)'}")
    print("  " + "-" * 55)
    print(f"  {'Fine-tuned (standard decoding)':<45} {original_wer:.2f}")
    print(f"  {'Fine-tuned + fixes (rep penalty + postproc)':<45} {fixed_wer:.2f}")
    print("  " + "-" * 55)
    improvement = original_wer - fixed_wer
    print(f"  {'Improvement from fixes':<45} {improvement:.2f}")
    print("=" * 60)
    
    # Targeted comparison
    improvements, regressions = targeted_comparison(results)
    
    # Save results
    fix_results = {
        "original_wer": original_wer,
        "fixed_wer": fixed_wer,
        "improvement": improvement,
        "fixes_applied": [
            "no_repeat_ngram_size=3",
            "repetition_penalty=1.2",
            "Devanagari script filtering (remove unwanted English)",
            "Consecutive repetition removal post-processing",
        ],
        "num_improved": len(improvements),
        "num_regressed": len(regressions),
        "top_improvements": improvements[:10],
        "regressions": regressions[:5],
    }
    
    with open(str(DATA_DIR / "fix_results.json"), "w", encoding="utf-8") as f:
        json.dump(fix_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Fix results saved to: {DATA_DIR / 'fix_results.json'}")
    print("\n✅ Fix implementation complete!")


if __name__ == "__main__":
    main()
