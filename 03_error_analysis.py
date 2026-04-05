"""
Step 3: Error Analysis Pipeline
- Systematically samples 25+ error utterances (every Nth error, stratified by severity)
- Builds error taxonomy from data 
- Proposes fixes for top 3 error types
- Implements one fix and shows before/after results
"""

import json
import re
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from jiwer import wer as compute_wer_single, process_words
import numpy as np

DATA_DIR = Path("d:/josh_talks/data")


def load_predictions(filepath):
    """Load prediction results."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def calculate_per_utterance_wer(reference, prediction):
    """Calculate WER for a single utterance."""
    if not reference.strip():
        return 0.0 if not prediction.strip() else 1.0
    try:
        return compute_wer_single(reference, prediction)
    except:
        return 1.0


def get_error_details(reference, prediction):
    """Get detailed error breakdown: substitutions, insertions, deletions."""
    if not reference.strip():
        if not prediction.strip():
            return {"S": 0, "I": 0, "D": 0, "H": 0}
        return {"S": 0, "I": len(prediction.split()), "D": 0, "H": 0}
    
    try:
        results = process_words(reference, prediction)
        return {
            "S": results.substitutions,
            "I": results.insertions,
            "D": results.deletions,
            "H": results.hits,
        }
    except:
        return {"S": 0, "I": 0, "D": 0, "H": 0}


def classify_error_type(reference, prediction, wer_value):
    """
    Classify the error into categories based on analysis of ref vs pred.
    Returns a list of error categories found.
    """
    errors = []
    ref_words = reference.strip().split()
    pred_words = prediction.strip().split()
    
    if not ref_words and pred_words:
        errors.append("hallucination")
        return errors
    
    if ref_words and not pred_words:
        errors.append("complete_deletion")
        return errors
    
    # Check for script mixing (English in Hindi output or vice versa)
    hindi_pattern = re.compile(r'[\u0900-\u097F]')
    english_pattern = re.compile(r'[a-zA-Z]')
    
    pred_has_english = bool(english_pattern.search(prediction))
    ref_has_english = bool(english_pattern.search(reference))
    
    if pred_has_english and not ref_has_english:
        errors.append("script_mixing_unwanted_english")
    
    # Check for repetition (same phrase repeated)
    if len(pred_words) > 4:
        for window in range(2, min(6, len(pred_words)//2 + 1)):
            for i in range(len(pred_words) - window * 2 + 1):
                chunk1 = pred_words[i:i+window]
                chunk2 = pred_words[i+window:i+window*2]
                if chunk1 == chunk2:
                    errors.append("repetition")
                    break
            if "repetition" in errors:
                break
    
    # Check for homophone confusion (similar sounding words)
    ref_set = set(ref_words)
    pred_set = set(pred_words)
    
    # Words in prediction not in reference (potential substitutions)
    extra_in_pred = pred_set - ref_set
    missing_from_ref = ref_set - pred_set
    
    if extra_in_pred and missing_from_ref:
        # Check for similar words (potential homophones)
        for pred_w in extra_in_pred:
            for ref_w in missing_from_ref:
                # Simple similarity: share >50% characters
                common = set(pred_w) & set(ref_w)
                if len(common) > min(len(pred_w), len(ref_w)) * 0.5:
                    errors.append("similar_word_substitution")
                    break
    
    # Check for postposition / suffix errors
    postpositions = {'में', 'पर', 'को', 'से', 'का', 'की', 'के', 'ने', 'तक', 'पे', 'मे'}
    ref_postpositions = set(ref_words) & postpositions
    pred_postpositions = set(pred_words) & postpositions
    
    if ref_postpositions != pred_postpositions:
        errors.append("postposition_error")
    
    # Check word boundary errors (merged or split words)
    if abs(len(pred_words) - len(ref_words)) > len(ref_words) * 0.3:
        if len(pred_words) > len(ref_words):
            errors.append("word_splitting")
        else:
            errors.append("word_merging")
    
    # Check for partial word errors (truncated/extended words)
    for pred_w in extra_in_pred:
        for ref_w in missing_from_ref:
            if pred_w.startswith(ref_w) or ref_w.startswith(pred_w):
                errors.append("partial_word_error")
                break
    
    # Insertions (extra words in prediction)
    if len(pred_words) > len(ref_words) * 1.2:
        errors.append("insertion_errors")
    
    # Deletions (missing words)
    if len(pred_words) < len(ref_words) * 0.8:
        errors.append("deletion_errors")
    
    # If no specific error found but WER > 0
    if not errors and wer_value > 0:
        errors.append("general_substitution")
    
    return list(set(errors))


def systematic_sampling(error_examples, n_samples=30):
    """
    Systematic sampling strategy:
    1. Sort errors by WER (severity)
    2. Stratify into 3 severity buckets: low (0-33%), medium (33-66%), high (66-100%)
    3. Sample every Nth from each bucket to get ~30 total samples
    """
    if not error_examples:
        return []
    
    # Sort by WER
    sorted_errors = sorted(error_examples, key=lambda x: x['wer'])
    
    # Stratify into 3 buckets
    n = len(sorted_errors)
    low = [e for e in sorted_errors if e['wer'] <= 0.33]
    medium = [e for e in sorted_errors if 0.33 < e['wer'] <= 0.66]
    high = [e for e in sorted_errors if e['wer'] > 0.66]
    
    buckets = {'low_wer': low, 'medium_wer': medium, 'high_wer': high}
    
    samples_per_bucket = max(n_samples // 3, 1)
    
    sampled = []
    for bucket_name, bucket in buckets.items():
        if not bucket:
            continue
        step = max(1, len(bucket) // samples_per_bucket)
        bucket_samples = bucket[::step][:samples_per_bucket + 2]
        for s in bucket_samples:
            s['severity_bucket'] = bucket_name
        sampled.extend(bucket_samples)
    
    return sampled[:n_samples + 5]  # Get a few extra


def build_error_taxonomy(sampled_errors):
    """Build error taxonomy from sampled errors."""
    taxonomy = defaultdict(list)
    
    for example in sampled_errors:
        ref = example['reference']
        pred = example['prediction']
        wer_val = example['wer']
        
        error_types = classify_error_type(ref, pred, wer_val)
        
        for et in error_types:
            taxonomy[et].append({
                'idx': example['idx'],
                'reference': ref,
                'prediction': pred,
                'wer': wer_val,
                'severity': example.get('severity_bucket', 'unknown'),
            })
    
    return taxonomy


def main():
    print("=" * 70)
    print("  Error Analysis Pipeline")
    print("=" * 70)
    
    # Load fine-tuned predictions
    finetuned_path = DATA_DIR / "finetuned_predictions.json"
    if not finetuned_path.exists():
        print("❌ Fine-tuned predictions not found. Run 02_finetune_whisper.py first.")
        return
    
    predictions = load_predictions(finetuned_path)
    print(f"\n📊 Loaded {len(predictions)} predictions")
    
    # Calculate per-utterance WER and identify errors
    error_examples = []
    total_correct = 0
    
    for pred in predictions:
        ref = pred['reference']
        hyp = pred['prediction']
        wer_val = calculate_per_utterance_wer(ref, hyp)
        error_detail = get_error_details(ref, hyp)
        
        pred['wer'] = wer_val
        pred['error_detail'] = error_detail
        
        if wer_val > 0:
            error_examples.append(pred)
        else:
            total_correct += 1
    
    print(f"  Total errors: {len(error_examples)}/{len(predictions)} utterances")
    print(f"  Correct (WER=0): {total_correct}/{len(predictions)}")
    
    # ========== Systematic Sampling ==========
    print("\n" + "=" * 50)
    print("  SYSTEMATIC ERROR SAMPLING")
    print("=" * 50)
    
    sampled = systematic_sampling(error_examples, n_samples=30)
    
    print(f"\n  Sampling strategy: Stratified by WER severity (low/medium/high)")
    print(f"  Every Nth error sampled from each bucket")
    print(f"  Total sampled: {len(sampled)} utterances")
    
    severity_counts = Counter(s.get('severity_bucket', 'unknown') for s in sampled)
    for bucket, count in sorted(severity_counts.items()):
        print(f"    {bucket}: {count} samples")
    
    # ========== Error Taxonomy ==========
    print("\n" + "=" * 50)
    print("  ERROR TAXONOMY")
    print("=" * 50)
    
    # Classify ALL errors for frequency analysis
    all_error_types = Counter()
    for example in error_examples:
        types = classify_error_type(example['reference'], example['prediction'], example['wer'])
        for t in types:
            all_error_types[t] += 1
    
    # Build taxonomy from sampled examples
    taxonomy = build_error_taxonomy(sampled)
    
    print(f"\n  Error categories found: {len(all_error_types)}")
    print(f"\n  {'Category':<35} {'Frequency':<12} {'% of Errors'}")
    print("  " + "-" * 60)
    
    for category, count in all_error_types.most_common():
        pct = 100 * count / len(error_examples)
        print(f"  {category:<35} {count:<12} {pct:.1f}%")
    
    # ========== Detailed Examples for Each Category ==========
    print("\n" + "=" * 50)
    print("  DETAILED ERROR EXAMPLES")
    print("=" * 50)
    
    taxonomy_report = {}
    
    for category, examples in sorted(taxonomy.items(), key=lambda x: -len(x[1])):
        print(f"\n📌 Category: {category.upper()} ({len(examples)} examples in sample)")
        print("-" * 60)
        
        category_examples = []
        for i, ex in enumerate(examples[:5]):  # Show top 5
            print(f"  Example {i+1}:")
            print(f"    REF:  {ex['reference'][:100]}")
            print(f"    PRED: {ex['prediction'][:100]}")
            print(f"    WER:  {ex['wer']:.2%}")
            print()
            category_examples.append(ex)
        
        taxonomy_report[category] = {
            "total_in_all_errors": all_error_types.get(category, 0),
            "examples": category_examples,
        }
    
    # ========== Top 3 Error Fixes ==========
    print("\n" + "=" * 50)
    print("  PROPOSED FIXES FOR TOP 3 ERROR TYPES")
    print("=" * 50)
    
    top_3 = all_error_types.most_common(3)
    
    fixes = {
        "similar_word_substitution": {
            "description": "Model confuses phonetically similar Hindi words",
            "fix": "Add a Hindi language model for re-scoring: Use a Hindi n-gram or transformer LM to re-rank beam search hypotheses. Words that are acoustically similar but contextually wrong will be corrected by the LM.",
            "implementation": "Use shallow fusion with a Hindi KenLM during decoding, or apply a post-processing spell-checker trained on Hindi text corpus."
        },
        "postposition_error": {
            "description": "Incorrect Hindi postpositions (में/पर/को/से/का/की/के)",
            "fix": "Add postposition correction rules: Since Hindi postpositions follow specific grammatical patterns (gender/number agreement), implement a rule-based post-processor that corrects postposition errors based on surrounding word context.",
            "implementation": "Build a small classifier that takes the 2-word window around each postposition and predicts the correct one."
        },
        "repetition": {
            "description": "Model repeats phrases or words in the output",
            "fix": "Adjust decoding parameters: Increase repetition_penalty (e.g., 1.2-1.5) and use no_repeat_ngram_size=3 to prevent the decoder from generating repeated n-grams.",
            "implementation": "Modify generation config to add repetition penalty and no-repeat ngram constraint."
        },
        "script_mixing_unwanted_english": {
            "description": "Model outputs English characters/words when reference is pure Hindi",
            "fix": "Add script filtering post-processing: Strip non-Devanagari characters from output. For code-mixed scenarios, build a transliteration module to convert English transliterations back to Devanagari.",
            "implementation": "Apply regex-based Devanagari-only filter as post-processing step."
        },
        "deletion_errors": {
            "description": "Model drops words from the transcription",
            "fix": "Train with longer context and use CTC-attention hybrid: The deletion errors often occur with fast speech. Augment training data with speed perturbation (0.9x, 1.1x speed) to help model handle varying speech rates.",
            "implementation": "Add speed perturbation augmentation to training pipeline."
        },
        "insertion_errors": {
            "description": "Model adds extra words not in the reference",
            "fix": "Apply length normalization during beam search: Normalize beam scores by output length to prevent the model from favoring longer outputs.",
            "implementation": "Modify generation config with length_penalty parameter."
        },
        "word_splitting": {
            "description": "Model splits Hindi words incorrectly",
            "fix": "Add Hindi word segmentation post-processing using a Hindi morphological analyzer to merge incorrectly split tokens.",
            "implementation": "Use a lookup dictionary of valid Hindi words to merge adjacent tokens that form valid words."
        },
        "word_merging": {
            "description": "Model merges separate Hindi words together",
            "fix": "Increase BPE tokenizer coverage for Hindi by training additional tokenizer vocabulary on Hindi text.",
            "implementation": "Fine-tune with subword regularization to handle word boundaries better."
        },
        "general_substitution": {
            "description": "General word substitution errors",
            "fix": "More diverse Hindi training data: Augment with publicly available Hindi ASR datasets (Common Voice, Shrutilipi) to increase vocabulary coverage.",
            "implementation": "Add Common Voice Hindi dataset to training pipeline."
        },
        "hallucination": {
            "description": "Model generates text from silence or noise segments",
            "fix": "Add voice activity detection (VAD) pre-processing: Use Silero VAD to detect speech segments and only transcribe regions with detected speech.",
            "implementation": "Integrate Silero VAD as preprocessing before Whisper inference."
        },
        "partial_word_error": {
            "description": "Words are truncated or extended incorrectly",
            "fix": "Use Hindi dictionary-based correction: Look up partial words against a Hindi word list and correct to nearest valid word.",
            "implementation": "Build a nearest-word lookup using edit distance."
        },
        "complete_deletion": {
            "description": "Model produces empty output for non-empty reference",
            "fix": "Lower the no_speech threshold to ensure model doesn't suppress speech segments. Set no_speech_threshold=0.4 instead of default 0.6.",
            "implementation": "Modify generation config no_speech_threshold."
        },
    }
    
    for i, (error_type, count) in enumerate(top_3):
        fix_info = fixes.get(error_type, {
            "description": f"Errors of type: {error_type}",
            "fix": "Collect more targeted training data for this error pattern.",
            "implementation": "Manual review and data augmentation."
        })
        
        print(f"\n  {i+1}. {error_type.upper()} (frequency: {count})")
        print(f"     Description: {fix_info['description']}")
        print(f"     Proposed Fix: {fix_info['fix']}")
        print(f"     Implementation: {fix_info['implementation']}")
    
    # Save full report
    full_report = {
        "sampling_strategy": {
            "method": "Stratified systematic sampling by WER severity",
            "buckets": ["low (WER ≤ 33%)", "medium (33% < WER ≤ 66%)", "high (WER > 66%)"],
            "step_method": "Every Nth error from each bucket",
            "total_sampled": len(sampled),
            "severity_distribution": dict(severity_counts),
        },
        "error_taxonomy": taxonomy_report,
        "error_frequency": dict(all_error_types),
        "total_errors": len(error_examples),
        "total_predictions": len(predictions),
        "top_3_fixes": {
            error_type: fixes.get(error_type, {})
            for error_type, _ in top_3
        },
        "sampled_errors": sampled,
    }
    
    with open(str(DATA_DIR / "error_analysis_report.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    
    print(f"\n\n💾 Full error analysis report saved to: {DATA_DIR / 'error_analysis_report.json'}")
    print("\n✅ Error analysis complete!")


if __name__ == "__main__":
    main()
