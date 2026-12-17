"""Proposed text control: preserve detection and original field order within 512.

This module does not train a model, write text caches or import historical runners.
It is tokenizer-agnostic; each encoder must apply its own official tokenizer.
"""
from __future__ import annotations


def union_length(intervals):
    ordered = sorted((a, b) for a, b in intervals if b > a)
    total = 0
    start = end = None
    for a, b in ordered:
        if start is None:
            start, end = a, b
        elif a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    return total + (0 if start is None else end - start)


def detection_preserved_full(tokenizer, full_text: str, detection: str, max_length: int = 512):
    """Return (constructed_text, tokenizer_encoding, numeric_audit).

    Full text must be the original three raw fields joined by literal newlines.
    No outcome or domain is accepted. Background cutoff is based on standalone
    background offsets and final re-tokenization, never a character/token ratio.
    Offset mapping and special masks are returned for verification only; model
    callers should retain input_ids and attention_mask.
    """
    if not tokenizer.is_fast:
        raise ValueError('Fast tokenizer with original-character offsets required')
    if tokenizer.truncation_side != 'right':
        raise ValueError('Historical comparison requires right truncation')
    if not isinstance(full_text, str) or not isinstance(detection, str):
        raise TypeError('Raw string inputs required')
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    budget = max_length - special_count
    if budget <= 0:
        raise ValueError('No content-token budget')
    if detection and not full_text.endswith(detection):
        raise ValueError('Full text does not end with exact raw detection')

    def encode(s, truncate=False):
        return tokenizer(s, padding=False, truncation=truncate,
                         max_length=max_length if truncate else None,
                         return_offsets_mapping=True, return_special_tokens_mask=True)

    original = encode(full_text)
    original_length = len(original['input_ids'])
    exam = encode(detection)
    constructed, mode, prefix_chars, attempts = full_text, 'original_full_unchanged', len(full_text) - len(detection), 0
    if not detection:
        encoding = encode(full_text, True)
        mode = 'empty_detection_original_full_right_truncation'
    elif original_length <= max_length:
        encoding = original
    elif len(exam['input_ids']) > max_length:
        constructed = detection
        encoding = encode(constructed, True)
        prefix_chars = 0
        mode = 'overlong_detection_only_right_truncation'
    else:
        # Strip exactly the final field-separator newline, never raw content.
        raw_prefix = full_text[:-len(detection)]
        if not raw_prefix.endswith('\n'):
            raise ValueError('Missing exact final raw field-separator newline')
        background = raw_prefix[:-1]
        bg = tokenizer(background, add_special_tokens=False, padding=False,
                       truncation=False, return_offsets_mapping=True)
        exam_content = len(exam['input_ids']) - special_count
        initial_background_tokens = min(len(bg['input_ids']), budget - exam_content)
        # Independent background/exam segmentation only proposes a cutoff.
        # Re-tokenize every candidate as a SINGLE string to enforce final budget.
        candidate_ends = [0]
        for a, b in bg['offset_mapping'][:initial_background_tokens]:
            if b > candidate_ends[-1]:
                candidate_ends.append(b)
        for cutoff in reversed(candidate_ends):
            attempts += 1
            proposed = background[:cutoff] + '\n' + detection if cutoff else detection
            encoded = encode(proposed)
            if len(encoded['input_ids']) <= max_length:
                constructed, encoding, prefix_chars = proposed, encoded, cutoff
                mode = 'background_prefix_plus_complete_detection' if cutoff else 'complete_detection_only'
                break
        else:
            raise AssertionError('Standalone detection fit but no candidate fit')

    assert len(encoding['input_ids']) <= max_length
    if detection:
        ds = len(constructed) - len(detection)
        visible_positions = {p - ds
                             for (a, b), special in zip(encoding['offset_mapping'], encoding['special_tokens_mask'])
                             if not special and b > ds and a < len(constructed)
                             for p in range(max(ds, a), min(len(constructed), b))}
        baseline_positions = {p
                              for (a, b), special in zip(exam['offset_mapping'], exam['special_tokens_mask'])
                              if not special
                              for p in range(a, b)}
        visible_chars = len(visible_positions)
        baseline_represented_chars = len(baseline_positions)
        baseline_visible_chars = len(baseline_positions & visible_positions)
        complete = visible_chars == len(detection)
        baseline_complete = baseline_positions <= visible_positions
        if mode != 'overlong_detection_only_right_truncation':
            # Tokenizers such as WordPiece can omit whitespace. Keep the exact
            # raw string and require every standalone-representable position,
            # rather than silently deleting whitespace or asserting raw coverage.
            assert constructed.endswith(detection)
            assert baseline_complete, 'Control lost a standalone-representable detection character'
    else:
        visible_chars, complete = 0, False
        baseline_represented_chars, baseline_visible_chars, baseline_complete = 0, 0, False
    if original_length <= max_length and detection:
        assert encoding['input_ids'] == original['input_ids'] and constructed == full_text
    return constructed, encoding, {
        'mode': mode, 'original_sequence_tokens': original_length,
        'exam_sequence_tokens': len(exam['input_ids']),
        'sequence_tokens': len(encoding['input_ids']), 'max_length': max_length,
        'special_tokens_per_sequence': special_count, 'content_budget': budget,
        'background_prefix_chars': prefix_chars,
        'raw_detection_chars': len(detection), 'visible_raw_detection_chars': visible_chars,
        'standalone_representable_detection_chars': baseline_represented_chars,
        'standalone_representable_detection_chars_visible': baseline_visible_chars,
        'all_standalone_representable_detection_characters_visible': int(baseline_complete),
        'all_detection_raw_characters_visible': int(complete),
        'input_changed': int(constructed != full_text), 'candidate_retokenization_attempts': attempts,
    }
