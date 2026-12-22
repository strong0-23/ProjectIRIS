# WO-002: held-out results and the model choice

22 Dec 2026, orchestrator. Issue #2. Run on the owner's PC with `research/bakeoff/heldout.py` (E31), once, after the
finalists were fixed in `docs/reports/wo002-bake-off-part2.md`. Decision: E33 in `docs/DECISIONS.md`.

## Summary

- **The fast readers held up.** On 340 pages that no reader had been scored on, PP-OCRv6 small made fewer silent errors than
  on all dev pages: 4.3% of words over all O4-clear pages, against 6.2% on dev, with the same CER (15.3%).
- **GLM-OCR kept its lead on receipts** (3.1% silent words against 8.8%) **but wrote text that is not on the page** on some
  unseen pages: 17.4% extra words on hard phone photos (0.2% on dev), 27.8% on OmniDocBench letters. It stays weak on tables.
- **PaddleOCR-VL-1.8 did not run:** its weights failed to load before any page was read. It was not run again (E33).
- **Chosen (owner, E33):** PP-OCRv6 small for text everywhere, PP-StructureV3's layout and table models for structure, no
  heavy reader in v1.0.

## What ran

- 340 held-out pages: 190 from O4-clear datasets and 150 from evaluation-only ones (E12), 30 to 40 per dataset.
- The owner's private photos: none. All of them were seen during development, so all are in the dev split (O7).
- Readers, settings and environments: exactly those of the part 2 dev run. Nothing was chosen or tuned on these pages, and no
  agent opened them; only the totals below left the owner's PC.

| finalist | result |
|---|---|
| `ppocrv6-small-rapidocr` | ok, 340 of 340 pages |
| `ppstructurev3-ppocrv6-small` | ok, 340 of 340 pages |
| `glm-ocr` | ok, 340 of 340 pages |
| `paddleocr-vl-1.8` | failed: weights download or load, before any page was read |

## Results

Silent words: wrong words that were neither flagged nor below the confidence threshold, over ground-truth words (E7). Extra
words: words that stand for no ground-truth word, over predicted words. TEDS: table structure and content, 0 to 1.

### O4-clear datasets (190 pages)

| category | reader | pages | silent words | CER | missed words | extra words | TEDS | fields / amounts found | flag recall | s/page (mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| **all O4-clear** | PP-OCRv6 small (RapidOCR files) | 190 | 4.3% | 15.3% | 8.5% | 6.6% | none | 96.2% / 98.8% | 14.1% | 1.0 |
| **all O4-clear** | PP-StructureV3 + PP-OCRv6 small | 190 | 5.2% | 17.4% | 8.0% | 7.7% | 0.82 | 96.2% / 99.2% | 19.6% | 2.0 |
| **all O4-clear** | GLM-OCR | 190 | 4.5% | 19.0% | 5.3% | 11.2% | 0.30 | 98.2% / 99.6% | 12.0% | 10.0 |
| receipts (CORD) | PP-OCRv6 small (RapidOCR files) | 30 | 8.8% | 10.9% | 7.5% | 4.5% | - | 95.2% / 98.5% | 4.1% | 0.4 |
| receipts (CORD) | PP-StructureV3 + PP-OCRv6 small | 30 | 8.1% | 14.4% | 8.4% | 7.1% | - | 94.6% / 99.0% | 4.4% | 1.2 |
| receipts (CORD) | GLM-OCR | 30 | 3.1% | 2.4% | 1.4% | 1.9% | - | 99.0% / 100.0% | 0.0% | 2.4 |
| invoices (FATURA) | PP-OCRv6 small (RapidOCR files) | 30 | 2.7% | 9.8% | 7.9% | 4.2% | - | 97.8% / 100.0% | 0.0% | 0.6 |
| invoices (FATURA) | PP-StructureV3 + PP-OCRv6 small | 30 | 3.6% | 9.6% | 8.1% | 4.4% | - | 98.9% / 100.0% | 0.0% | 1.6 |
| invoices (FATURA) | GLM-OCR | 30 | 5.5% | 16.0% | 12.5% | 5.3% | - | 96.8% / 98.0% | 0.6% | 6.1 |
| letters (DocLayNet) | PP-OCRv6 small (RapidOCR files) | 30 | 4.6% | 14.7% | 7.4% | 7.3% | - | - | 4.7% | 1.6 |
| letters (DocLayNet) | PP-StructureV3 + PP-OCRv6 small | 30 | 4.8% | 13.9% | 4.6% | 8.1% | - | - | 2.1% | 2.2 |
| letters (DocLayNet) | GLM-OCR | 30 | 4.9% | 12.0% | 7.7% | 3.7% | - | - | 2.5% | 11.8 |
| tables (PubTabNet) | PP-OCRv6 small (RapidOCR files) | 40 | 8.2% | 11.6% | 5.4% | 5.9% | none | - | 4.7% | 0.8 |
| tables (PubTabNet) | PP-StructureV3 + PP-OCRv6 small | 40 | 4.8% | 8.1% | 1.9% | 6.1% | 0.92 | - | 1.6% | 1.5 |
| tables (PubTabNet) | GLM-OCR | 40 | 16.3% | 14.4% | 4.8% | 6.0% | 0.40 | - | 20.3% | 8.9 |
| tables (TabRecSet) | PP-OCRv6 small (RapidOCR files) | 30 | - | - | - | - | none | - | - | 0.8 |
| tables (TabRecSet) | PP-StructureV3 + PP-OCRv6 small | 30 | - | - | - | - | 0.69 | - | - | 2.3 |
| tables (TabRecSet) | GLM-OCR | 30 | - | - | - | - | 0.17 | - | - | 7.2 |
| hard phone photos (SmartDoc) | PP-OCRv6 small (RapidOCR files) | 30 | 3.1% | 18.1% | 10.2% | 6.8% | - | - | 28.7% | 1.7 |
| hard phone photos (SmartDoc) | PP-StructureV3 + PP-OCRv6 small | 30 | 5.7% | 24.1% | 11.7% | 8.7% | - | - | 31.5% | 3.2 |
| hard phone photos (SmartDoc) | GLM-OCR | 30 | 1.0% | 26.4% | 2.7% | 17.4% | - | - | 12.7% | 23.6 |

### Evaluation-only datasets (150 pages, E12; never trained on)

| category | reader | pages | silent words | CER | missed words | extra words | TEDS | fields / amounts found | flag recall | s/page (mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| **all evaluation-only** | PP-OCRv6 small (RapidOCR files) | 150 | 9.7% | 9.3% | 4.7% | 5.1% | none | 77.4% / 69.9% | 1.6% | 1.7 |
| **all evaluation-only** | PP-StructureV3 + PP-OCRv6 small | 150 | 9.2% | 8.5% | 4.8% | 4.7% | 0.73 | 79.9% / 73.7% | 1.1% | 2.2 |
| **all evaluation-only** | GLM-OCR | 150 | 7.3% | 18.6% | 5.7% | 10.9% | 0.32 | 82.0% / 71.4% | 1.8% | 254.9 |
| forms (FUNSD) | PP-OCRv6 small (RapidOCR files) | 30 | 18.5% | 20.5% | 14.3% | 7.3% | - | 77.4% / 69.9% | 3.3% | 0.8 |
| forms (FUNSD) | PP-StructureV3 + PP-OCRv6 small | 30 | 21.9% | 25.3% | 13.6% | 8.8% | - | 79.9% / 73.7% | 3.3% | 1.5 |
| forms (FUNSD) | GLM-OCR | 30 | 17.5% | 31.0% | 20.3% | 6.7% | - | 82.0% / 71.4% | 2.2% | 6.4 |
| letters (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 30 | 9.5% | 9.7% | 3.7% | 7.0% | none | - | 0.4% | 2.6 |
| letters (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 30 | 7.4% | 7.1% | 3.4% | 6.1% | 0.85 | - | 0.7% | 3.5 |
| letters (OmniDocBench) | GLM-OCR | 30 | 9.9% | 47.1% | 6.9% | 27.8% | 0.21 | - | 0.9% | 1230.2 |
| books (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 30 | 8.8% | 11.0% | 4.0% | 7.2% | none | - | 0.6% | 2.1 |
| books (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 30 | 7.8% | 5.9% | 3.0% | 5.9% | 0.74 | - | 0.4% | 2.6 |
| books (OmniDocBench) | GLM-OCR | 30 | 7.5% | 7.0% | 5.5% | 5.0% | 0.50 | - | 2.3% | 19.2 |
| newspapers (BLN600) | PP-OCRv6 small (RapidOCR files) | 30 | 8.8% | 5.2% | 3.7% | 2.2% | - | - | 2.7% | 2.0 |
| newspapers (BLN600) | PP-StructureV3 + PP-OCRv6 small | 30 | 9.3% | 6.9% | 5.6% | 2.2% | - | - | 0.3% | 2.0 |
| newspapers (BLN600) | GLM-OCR | 30 | 1.7% | 0.7% | 0.8% | 0.2% | - | - | 3.3% | 15.5 |
| screenshots (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 30 | 5.4% | 5.0% | 3.3% | 2.0% | none | - | 1.1% | 0.7 |
| screenshots (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 30 | 5.2% | 2.5% | 2.2% | 1.3% | 0.32 | - | 1.1% | 1.3 |
| screenshots (OmniDocBench) | GLM-OCR | 30 | 9.0% | 3.2% | 4.5% | 0.8% | 0.48 | - | 2.5% | 3.2 |

### Held-out against dev (same scoring; dev = the 120-page subset, 10 pages per dataset, so noisy)

| category | reader | silent words, dev -> held-out | CER, dev -> held-out | extra words, dev -> held-out |
|---|---|---|---|---|
| receipts (CORD) | PP-OCRv6 small (RapidOCR files) | 14.2% -> 8.8% | 12.6% -> 10.9% | 5.1% -> 4.5% |
| receipts (CORD) | PP-StructureV3 + PP-OCRv6 small | 13.4% -> 8.1% | 14.2% -> 14.4% | 7.9% -> 7.1% |
| receipts (CORD) | GLM-OCR | 3.5% -> 3.1% | 5.7% -> 2.4% | 2.4% -> 1.9% |
| invoices (FATURA) | PP-OCRv6 small (RapidOCR files) | 5.6% -> 2.7% | 13.5% -> 9.8% | 7.5% -> 4.2% |
| invoices (FATURA) | PP-StructureV3 + PP-OCRv6 small | 5.3% -> 3.6% | 13.8% -> 9.6% | 8.8% -> 4.4% |
| invoices (FATURA) | GLM-OCR | 5.3% -> 5.5% | 12.6% -> 16.0% | 6.2% -> 5.3% |
| letters (DocLayNet) | PP-OCRv6 small (RapidOCR files) | 4.4% -> 4.6% | 8.1% -> 14.7% | 2.7% -> 7.3% |
| letters (DocLayNet) | PP-StructureV3 + PP-OCRv6 small | 4.3% -> 4.8% | 3.7% -> 13.9% | 1.7% -> 8.1% |
| letters (DocLayNet) | GLM-OCR | 4.3% -> 4.9% | 4.9% -> 12.0% | 0.7% -> 3.7% |
| tables (PubTabNet) | PP-OCRv6 small (RapidOCR files) | 8.6% -> 8.2% | 9.3% -> 11.6% | 1.8% -> 5.9% |
| tables (PubTabNet) | PP-StructureV3 + PP-OCRv6 small | 5.1% -> 4.8% | 13.8% -> 8.1% | 8.0% -> 6.1% |
| tables (PubTabNet) | GLM-OCR | 6.3% -> 16.3% | 9.1% -> 14.4% | 2.2% -> 6.0% |
| hard phone photos (SmartDoc) | PP-OCRv6 small (RapidOCR files) | 8.3% -> 3.1% | 27.6% -> 18.1% | 5.7% -> 6.8% |
| hard phone photos (SmartDoc) | PP-StructureV3 + PP-OCRv6 small | 10.3% -> 5.7% | 28.9% -> 24.1% | 5.9% -> 8.7% |
| hard phone photos (SmartDoc) | GLM-OCR | 0.8% -> 1.0% | 3.0% -> 26.4% | 0.2% -> 17.4% |
| forms (FUNSD) | PP-OCRv6 small (RapidOCR files) | 13.6% -> 18.5% | 22.1% -> 20.5% | 12.3% -> 7.3% |
| forms (FUNSD) | PP-StructureV3 + PP-OCRv6 small | 16.6% -> 21.9% | 21.8% -> 25.3% | 8.5% -> 8.8% |
| forms (FUNSD) | GLM-OCR | 17.0% -> 17.5% | 31.7% -> 31.0% | 16.8% -> 6.7% |
| letters (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 7.1% -> 9.5% | 12.3% -> 9.7% | 9.9% -> 7.0% |
| letters (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 5.8% -> 7.4% | 10.0% -> 7.1% | 9.7% -> 6.1% |
| letters (OmniDocBench) | GLM-OCR | 4.2% -> 9.9% | 21.8% -> 47.1% | 2.4% -> 27.8% |
| books (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 6.9% -> 8.8% | 3.4% -> 11.0% | 2.6% -> 7.2% |
| books (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 6.7% -> 7.8% | 6.0% -> 5.9% | 3.2% -> 5.9% |
| books (OmniDocBench) | GLM-OCR | 7.6% -> 7.5% | 8.4% -> 7.0% | 2.3% -> 5.0% |
| newspapers (BLN600) | PP-OCRv6 small (RapidOCR files) | 9.2% -> 8.8% | 3.6% -> 5.2% | 3.3% -> 2.2% |
| newspapers (BLN600) | PP-StructureV3 + PP-OCRv6 small | 9.3% -> 9.3% | 2.9% -> 6.9% | 3.1% -> 2.2% |
| newspapers (BLN600) | GLM-OCR | 1.5% -> 1.7% | 0.6% -> 0.7% | 0.2% -> 0.2% |
| screenshots (OmniDocBench) | PP-OCRv6 small (RapidOCR files) | 4.7% -> 5.4% | 2.2% -> 5.0% | 1.2% -> 2.0% |
| screenshots (OmniDocBench) | PP-StructureV3 + PP-OCRv6 small | 4.3% -> 5.2% | 2.3% -> 2.5% | 0.6% -> 1.3% |
| screenshots (OmniDocBench) | GLM-OCR | 14.0% -> 9.0% | 6.9% -> 3.2% | 0.0% -> 0.8% |

## What the numbers say

- **No overfitting on the fast path.** Against all their dev pages (297 O4-clear pages), both fast finalists made fewer silent
  errors on held-out receipts, invoices and hard photos, and about as many on letters and tables (within 0.7 points). CER rose
  on DocLayNet letters (7.6% to 14.7% for PP-OCRv6 small); it rose for GLM-OCR too, so it points at those pages more than at
  the readers. The evaluation-only sets are a little worse for every reader alike.
- **Receipts:** GLM-OCR is clearly the most accurate (CER 2.4% against 10.9%). PP-OCRv6 small still finds 95% of the receipt
  fields and 98.5% of the amounts in its text, but 8.8% of its words are wrong without a flag. Closing that gap is the job of
  the never-silent checks (milestone 3).
- **Tables:** PP-StructureV3 is the only finalist that rebuilds tables (TEDS 0.92 on PubTabNet, 0.69 on TabRecSet).
- **GLM-OCR's extra text:** on some unseen pages it repeated or invented text, and a few pages took very long. Without a
  repetition stop, a time limit per page and a second reader to compare with, that text would reach the user unflagged.
- **Flags:** every finalist flags only a small share of its own errors (flag recall 12% to 20% overall). Confidence alone will
  not keep the engine from being silent.
- Reading times are from a desktop PC that was also used for other work; treat them as rough.

## Not checked

- The owner's own receipts on unseen photos (none in the held-out split).
- PaddleOCR-VL-1.8 on held-out pages.
- Paddle's official PP-OCRv6 small files alone (`ppocrv6-small-paddle`) on held-out pages. They ran inside
  `ppstructurev3-ppocrv6-small`, and on dev they scored the same as RapidOCR's files (6.7% silent words each).
