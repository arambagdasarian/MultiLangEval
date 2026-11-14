# Data

| Path | Tracked in git | Contents |
|---|---|---|
| `raw/` | no | Source corpora (human-written and AI-generated English). Record here how each was obtained. |
| `translated/translation_cache.jsonl` | yes | Every translation produced, keyed by (method, source, target, text). |
| `detections/pangram_cache.jsonl` | yes | Every Pangram response, keyed by text hash. |

The two cache files are committed on purpose. Pangram credits and API calls are
paid for once and shared, so pull before running anything and push after.

## Sources

Not chosen yet. Fill in dataset name, URL, license, date range, and sampling
procedure for each corpus once decided.
