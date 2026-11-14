"""End-to-end check on one short text: translate both ways, then detect.

Costs at most 5 Pangram credits and two short Claude calls. Results are cached,
so re-running is free.

    uv run python scripts/smoke_test.py [pivot_language_code]
"""

import sys

from multilangeval.detect import Detector
from multilangeval.features import paired_tfidf_similarity
from multilangeval.translate import ClaudeTranslator, GoogleTranslator

TEXT = (
    "In the realm of modern statistics, it is important to note that sparse signals "
    "play a pivotal role in a wide range of applications. Furthermore, detecting such "
    "signals requires a nuanced understanding of both the underlying data and the "
    "multifaceted landscape of available methods. This comprehensive overview delves "
    "into the key considerations that practitioners should bear in mind when navigating "
    "these challenges, ultimately fostering a deeper appreciation of the field."
)

pivot = sys.argv[1] if len(sys.argv) > 1 else "yo"
detector = Detector()
versions = {"original": TEXT}
for translator in (GoogleTranslator(), ClaudeTranslator()):
    forward, back = translator.roundtrip(TEXT, pivot)
    versions[f"{translator.method} forward ({pivot})"] = forward
    versions[f"{translator.method} roundtrip"] = back

print(f"{'version':<24}{'fraction_ai':>12}{'tfidf_sim':>11}  prediction")
for name, text in versions.items():
    r = detector.detect(text)
    sim = paired_tfidf_similarity([TEXT], [text])[0] if "forward" not in name else float("nan")
    print(f"{name:<24}{r['fraction_ai']:>12.2f}{sim:>11.2f}  {r['prediction_short']}")
