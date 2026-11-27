import hashlib
import re

from .models import TrainingExample

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(sk-|zsk-|zek-|zgk-|zfg-|pa-|AKIA)[A-Za-z0-9_-]{8,}\b"), "[REDACTED_SECRET]"),
]


def scrub_text(text: str) -> tuple[str, int]:
    cleaned = text
    scrubbed = 0
    for pattern, token in _PII_PATTERNS:
        cleaned, count = pattern.subn(token, cleaned)
        scrubbed += count
    return cleaned, scrubbed


def curate_training_dataset(
    examples: list[TrainingExample],
) -> tuple[list[TrainingExample], int, int, str]:
    """Deduplicates training pairs and scrubs PII/secrets before GPU fine-tuning."""
    seen_hashes: set[str] = set()
    curated: list[TrainingExample] = []
    duplicates = 0
    total_scrubbed = 0
    digest_acc = hashlib.sha256()

    for ex in examples:
        inst_clean, c1 = scrub_text(ex.instruction.strip())
        ctx_clean, c2 = scrub_text(ex.context.strip())
        resp_clean, c3 = scrub_text(ex.response.strip())
        total_scrubbed += c1 + c2 + c3

        canonical = f"{inst_clean}|{ctx_clean}|{resp_clean}"
        row_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if row_hash in seen_hashes:
            duplicates += 1
            continue

        seen_hashes.add(row_hash)
        digest_acc.update(row_hash.encode("utf-8"))
        curated.append(
            TrainingExample(
                instruction=inst_clean,
                context=ctx_clean,
                response=resp_clean,
            )
        )

    return curated, duplicates, total_scrubbed, digest_acc.hexdigest()
