# WO-002 model bake-off, part 2: fairer scoring, two readers repaired, finalist proposal

Part 2 of issue #2 (coding agent, 18 Dec 2026, on the owner's PC; D7 added 19 Dec 2026). Development pages only. **No held-out
page was read.** Names, weights and licences of the candidates are in part 1's report.

**In short**
- **The ground truth was a large part of the problem.** With it corrected, the PP-OCRv6 readers miss 7 to
  13% of words on the public subset instead of 23 to 28%.
- **PaddleOCR-VL-1.8 was set up wrongly by us.** Read region by region, as its model card documents, its CER
  falls from 48.9% to 4.5% (same pages, same scoring), and it now returns tables (TEDS 0.86).
- **Granite-Docling's loops:** the model's own. With its documented settings it still loops on 25 of 110 public pages
  (27 before). It is not proposed.
- **Proposed finalists.** Fast path: `ppstructurev3-ppocrv6-small` and `ppocrv6-small-rapidocr`. Heavy path:
  `paddleocr-vl-1.8` and `glm-ocr`. Reasons in section 6, held-out command in section 7.
- **D7 is done: GLM-OCR stays in whole-page mode.** Read by regions it makes as many silent errors (4.51% against
  4.49% of words) and finds slightly fewer receipt fields, at half the speed. Comparison: end of section 4.
- **Text outside the layout regions no longer disappears** (E32). PaddleOCR-VL misses fewer words (3.0% -> 2.4%
  public, 3.2% -> 1.7% evaluation-only), but returns more extra words.

How to read the numbers:
- All rates are percentages. **Silent** = wrong, and not marked as doubtful (E3). Lower is better, except
  for "fields found" and TEDS (table quality, 0 to 1).
- "Subset" is the fixed 120 pages every candidate read (E21), 10 per dataset. Differences of one or two points
  on 10 pages mean little. "Full" is all 522 dev pages, read by the ten fast candidates.
- `*` = evaluation-only data (E11), always reported apart.

## 1. Scoring: what changed

| change | where | effect |
|---|---|---|
| FATURA text = `OTHER` region + only the region lines it lacks (D5) | `datasets/fatura.py`, E29 | text no longer counted twice |
| Silent errors on matched words only; invented or repeated words are "extra words", with a "repetition" flag per page | `silent.py`, `repetition.py`, E7 amendment | no silent rate can exceed 100% |
| New: "fields found in text" and "amounts found" | `fields.py`, E7 amendment | readers without field extraction can be judged on receipts, invoices and forms, private photos included |
| Formulas and dot leaders normalised alike on both sides | `mathtext.py`, `iris-norm/2`, E28 | no penalty for a different notation of the same print |
| Ground truth says when it is incomplete | `gt.py`, `doclaynet.py`, `omnidocbench.py`, E29 | a reader is not punished for text the annotators left out |

All results are now `iris-results/2`. They cannot be compared with part 1's numbers.

### Why every reader did badly on DocLayNet letters and on screenshots

**It was mostly the ground truth**, checked on dev pages only.

- **DocLayNet.** Dots of dot leaders counted as words: 2,283 in 45 pages, 2,086 of them on one contents
  page. 7 pages have formulas whose PDF text is scrambled; 2 pages have a letter-spaced text layer. Now 36 pages
  are complete, 7 are marked incomplete and 2 have no text ground truth.
- **DocLayNet, line order.** The converter sorted lines by height, which mixed neighbouring columns. Readers that
  return whole paragraphs could not match that. Lines now keep the PDF's own order.
- **Screenshots (OmniDocBench).** The annotators left printed text out (formulas, masked regions, untranscribed
  blocks) on 18 of 45 pages. The same holds for 21 of 45 book pages and 12 of 45 letters. These pages no longer count
  for CER or extra words; wrong and missed words still do.
- **Left as it is:** OmniDocBench's own transcription errors, and real reader errors such as `$` read as `S`.

Same predictions, old and new scoring (full dev pages):

| category | reader | silent words % | CER % | missed words % |
|---|---|---|---|---|
| letters (DocLayNet) | ppocrv6-small-rapidocr | 7.2 -> **4.1** | 13.3 -> **7.6** | 19.4 -> **6.4** |
| letters (DocLayNet) | ppocrv6-medium-paddle | 7.0 -> **3.6** | 11.9 -> **6.1** | 18.5 -> **5.4** |
| letters (DocLayNet) | doctr | 8.1 -> **4.8** | 14.2 -> **7.1** | 19.7 -> **5.2** |
| screenshots (OmniDocBench)* | ppocrv6-small-rapidocr | 25.3 -> **5.1** | 15.8 -> **3.2** | 5.5 -> **3.3** |
| screenshots (OmniDocBench)* | ppocrv6-medium-paddle | 25.3 -> **3.8** | 16.1 -> **3.4** | 6.3 -> **4.2** |
| screenshots (OmniDocBench)* | doctr | 27.3 -> **9.8** | 17.5 -> **5.5** | 7.0 -> **5.2** |
| books (OmniDocBench)* | ppocrv6-small-rapidocr | 24.8 -> **6.2** | 15.8 -> **6.7** | 3.0 -> **2.3** |
| books (OmniDocBench)* | ppocrv6-medium-paddle | 26.2 -> **6.0** | 16.3 -> **7.5** | 2.8 -> **2.3** |
| books (OmniDocBench)* | doctr | 24.1 -> **11.6** | 19.3 -> **13.4** | 8.6 -> **8.3** |
| letters (OmniDocBench)* | ppocrv6-small-rapidocr | 21.8 -> **7.5** | 16.4 -> **7.9** | 5.3 -> **3.0** |
| letters (OmniDocBench)* | ppocrv6-medium-paddle | 21.8 -> **7.6** | 16.6 -> **7.8** | 5.9 -> **3.3** |
| letters (OmniDocBench)* | doctr | 22.5 -> **12.1** | 18.2 -> **11.1** | 7.3 -> **4.3** |
| invoices (FATURA) | ppocrv6-small-rapidocr | 6.8 -> **5.1** | 45.8 -> **13.0** | 42.8 -> **8.1** |
| invoices (FATURA) | ppocrv6-medium-paddle | 7.3 -> **6.4** | 45.4 -> **12.1** | 42.7 -> **7.5** |
| invoices (FATURA) | doctr | 6.3 -> **3.6** | 45.4 -> **12.3** | 41.3 -> **5.8** |

## 2. The two looping readers

### PaddleOCR-VL-1.8: our setup, now fixed

We sent it the whole page with the prompt "OCR:". Its model card documents pages only as a pipeline: a layout
model (PP-DocLayoutV4) finds the regions, then the model reads each one with the prompt for its kind. The reader
now does that, with PaddleX's published settings (E30). Nothing was tuned to a page (E20).

Same scoring and ground truth, 120 subset pages including the private photos. "With E32" is the final reading: text
lines outside the regions are read too.

| | silent words % | CER % | missed words % | extra words % | pages with repetition | fields found % | TEDS | s/page |
|---|---|---|---|---|---|---|---|---|
| public, old setup | 8.5 | 48.9 | 4.7 | 32.4 | 4 | 94.5 | 0.000 | 45.0 |
| public, new setup | 2.0 | 4.2 | 3.0 | 2.2 | 1 | 92.2 | 0.856 | 15.8 |
| public, **new setup with E32** | **2.0** | **4.5** | **2.4** | **3.2** | **1** | 93.8 | **0.856** | 14.9 |
| evaluation-only*, old setup | 4.6 | 11.0 | 6.1 | 3.7 | 0 | 84.9 | 0.000 | 26.0 |
| evaluation-only*, new setup | 4.1 | 7.0 | 3.2 | 3.6 | 0 | 77.4 | 0.684 | 14.8 |
| evaluation-only*, **new setup with E32** | **4.4** | **6.4** | **1.7** | 5.4 | 0 | 84.0 | **0.684** | 14.4 |

("Public" contains the private photos' fields, as in all totals.) The documented pipeline was worse
than whole pages in three places. E32 repairs the second and part of the first:

- **Receipts and forms.** Fields found on the private photos fell from 93.9% to 84.1%, and amounts from 96.4% to
  83.9%. **E32 does not change these two numbers**, so the losses are not lines outside the regions. On FUNSD
  forms fields fell from 84.9% to 77.4% and are back at 84.0% with E32; on CORD receipts they rise from 93.5% to 97.2%.
- **Text inside "images" was dropped without a warning.** On one FUNSD form the layout model calls 63% of the page
  an image, which the pipeline does not read: 166 words were missing. With E32 it is 16.
- **It guesses at unreadable text.** On receipts whose header was pixelated for privacy it writes invented words.
  Extra words on CORD rise from 4.0% to 20.9% (22.2% with E32). Its confidence marks most of them as doubtful (about 6%
  are silent).

**What E32 costs.** Of 6,841 text lines on the 120 pages, 326 lay outside the regions read. The model read 321 of
them; 5 carry the flag `outside-regions`. Where a region cuts through a line, the whole line is read again and part of
its text appears twice: extra words rise from 2.2% to 3.2% (public) and from 3.6% to 5.4% (evaluation-only). Such
repeats are not flagged. Merging them belongs to a later stage; I did not tune the rule to these pages (E20).

One TabRecSet page still repeats itself, and two receipts took over 80 seconds each.

### Granite-Docling-258M: the model, not our setup

The settings already matched its model card and Docling's own preset: prompt, image preparation, greedy decoding,
8,192 tokens. Docling's preset has no guard against repetition. Two things were changed, both harmless to the
text: the key-value cache is on (faster), and reading stops at the closing tag.

| | silent words % | CER % | missed words % | extra words % | pages with repetition | fields found % | TEDS | s/page |
|---|---|---|---|---|---|---|---|---|
| public, first reading | 30.9 | 156.6 | 19.1 | 65.6 | 19 | 49.6 | 0.549 | 109.5 |
| public, read again | 31.5 | 104.3 | 19.9 | 46.1 | 18 | 52.0 | 0.503 | 83.7 |
| evaluation-only*, first reading | 15.1 | 120.3 | 3.3 | 58.4 | 12 | 46.2 | 0.673 | 101.5 |
| evaluation-only*, read again | 13.9 | 90.6 | 3.1 | 53.7 | 10 | 62.3 | 0.672 | 80.2 |

- **The loops stayed.** Of the 110 public pages, 25 loop now and 27 did before; 22 are the same pages. All 10 hard
  phone photos loop, and 7 of 10 forms. Those 25 pages take two thirds of the reading time.
- **The differences between the two readings are most likely chance.** In half precision the next word is often a
  near tie, so the cache's tiny rounding differences can tip it. In a full-precision test both ways gave the same
  text.
- **It is good on clean printed pages:** 2.7% silent words on DocLayNet and 4.7% on screenshots, with no loops.

## 3. Results, all candidates

Existing predictions re-scored; only Granite-Docling and PaddleOCR-VL-1.8 were read again. Arrows show
old -> new. For those two, the arrow contains both the new scoring and the new reading; section 2 separates
them. `paddleocr-vl-1.8` is the final reading, with E32. `glm-ocr-regions` is new and has no old value.

### Public datasets (O4-clear), subset

| candidate | silent words % | CER % | missed words % | extra words % | pages with repetition | fields found % | TEDS |
|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 10.7 -> **9.1** | 25.3 -> **17.9** | 25.1 -> **9.3** | 4.8 | 0 | 89.8 | 0.000 |
| ppocrv6-small-rapidocr | 8.6 -> **6.7** | 24.4 -> **16.6** | 25.8 -> **10.3** | 4.2 | 0 | 94.1 | 0.000 |
| ppocrv6-medium-rapidocr | 8.2 -> **6.4** | 25.0 -> **17.5** | 28.0 -> **13.2** | 3.6 | 0 | 92.2 | 0.000 |
| ppocrv6-tiny-paddle | 9.7 -> **7.5** | 25.3 -> **17.7** | 26.9 -> **11.6** | 5.4 | 0 | 89.8 | 0.000 |
| ppocrv6-small-paddle | 8.4 -> **6.7** | 23.1 -> **15.1** | 25.4 -> **9.8** | 3.9 | 0 | 94.1 | 0.000 |
| ppocrv6-medium-paddle | 7.9 -> **6.0** | 20.2 -> **11.6** | 23.5 -> **7.2** | 3.5 | 0 | 94.5 | 0.000 |
| doctr | 26.9 -> **32.5** | 41.6 -> **36.6** | 22.3 -> **5.4** | 1.9 | 0 | 94.9 | 0.525 |
| ppstructurev3-ppocrv6-tiny | 10.7 -> **8.0** | 26.1 -> **18.3** | 26.4 -> **10.8** | 5.8 | 0 | 89.5 | 0.795 |
| ppstructurev3-ppocrv6-small | 9.6 -> **7.1** | 24.1 -> **15.8** | 25.2 -> **9.4** | 4.7 | 0 | 94.1 | 0.807 |
| ppstructurev3-ppocrv6-medium | 9.0 -> **6.2** | 21.3 -> **12.4** | 23.4 -> **6.9** | 4.3 | 0 | 94.5 | 0.811 |
| florence2-base | 9.0 -> **8.4** | 68.6 -> **65.4** | 55.6 -> **46.7** | 14.5 | 1 | 76.2 | 0.000 |
| florence2-large | 10.8 -> **10.5** | 65.5 -> **62.5** | 38.9 -> **24.3** | 17.9 | 0 | 84.8 | 0.000 |
| granite-docling-258m | 147.8 -> **31.5** | 147.7 -> **104.3** | 34.9 -> **19.9** | 46.1 | 18 | 52.0 | 0.503 |
| glm-ocr | 8.5 -> **3.1** | 21.8 -> **5.2** | 23.9 -> **4.3** | 1.1 | 1 | 96.1 | 0.353 |
| glm-ocr-regions | **3.3** | **6.8** | **3.7** | 3.5 | 3 | 96.1 | 0.771 |
| paddleocr-vl-1.8 | 43.0 -> **2.0** | 56.9 -> **4.5** | 23.6 -> **2.4** | 3.2 | 1 | 93.8 | 0.856 |

### Evaluation-only datasets*, subset

| candidate | silent words % | CER % | missed words % | extra words % | pages with repetition | fields found % | TEDS |
|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 22.9 -> **12.9** | 13.8 -> **9.5** | 4.4 -> **3.7** | 5.8 | 0 | 68.9 | 0.000 |
| ppocrv6-small-rapidocr | 20.7 -> **8.1** | 12.8 -> **7.9** | 3.7 -> **2.8** | 5.9 | 0 | 78.3 | 0.000 |
| ppocrv6-medium-rapidocr | 20.5 -> **7.4** | 12.9 -> **7.9** | 3.9 -> **3.0** | 5.7 | 0 | 78.3 | 0.000 |
| ppocrv6-tiny-paddle | 22.5 -> **12.6** | 13.1 -> **8.6** | 4.4 -> **3.8** | 5.3 | 0 | 74.5 | 0.000 |
| ppocrv6-small-paddle | 20.1 -> **8.2** | 12.2 -> **7.5** | 3.9 -> **3.0** | 5.1 | 0 | 80.2 | 0.000 |
| ppocrv6-medium-paddle | 20.6 -> **7.3** | 12.8 -> **7.6** | 3.7 -> **3.0** | 5.6 | 0 | 78.3 | 0.000 |
| doctr | 22.3 -> **11.0** | 15.2 -> **11.2** | 5.3 -> **4.6** | 7.5 | 0 | 80.2 | 0.339 |
| ppstructurev3-ppocrv6-tiny | 22.5 -> **12.2** | 13.0 -> **8.6** | 4.3 -> **3.8** | 5.6 | 0 | 75.5 | 0.521 |
| ppstructurev3-ppocrv6-small | 20.3 -> **7.9** | 12.3 -> **7.5** | 4.0 -> **3.1** | 5.5 | 0 | 80.2 | 0.520 |
| ppstructurev3-ppocrv6-medium | 20.6 -> **7.1** | 12.6 -> **7.5** | 3.6 -> **2.8** | 5.9 | 0 | 79.2 | 0.519 |
| florence2-base | 9.6 -> **7.4** | 51.4 -> **47.6** | 36.0 -> **35.6** | 4.9 | 0 | 55.7 | 0.000 |
| florence2-large | 10.2 -> **6.3** | 54.5 -> **51.2** | 37.7 -> **37.2** | 10.2 | 2 | 61.3 | 0.000 |
| granite-docling-258m | 148.5 -> **13.9** | 108.6 -> **90.6** | 3.8 -> **3.1** | 53.7 | 10 | 62.3 | 0.672 |
| glm-ocr | 14.5 -> **5.6** | 19.1 -> **11.6** | 8.6 -> **8.0** | 3.0 | 0 | 84.9 | 0.177 |
| glm-ocr-regions | **5.5** | **6.2** | **2.6** | 4.6 | 0 | 82.1 | 0.702 |
| paddleocr-vl-1.8 | 14.5 -> **4.4** | 19.0 -> **6.4** | 7.1 -> **1.7** | 5.4 | 0 | 84.0 | 0.684 |

### Cost (subset)

| candidate | device | s/page | peak RAM MB | peak VRAM MB | models MB |
|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | CPU | 0.57 | 993 | - | 7 |
| ppocrv6-small-rapidocr | CPU | 1.33 | 1,022 | - | 32 |
| ppocrv6-medium-rapidocr | CPU | 4.35 | 1,386 | - | 139 |
| ppocrv6-tiny-paddle | CPU | 0.54 | 3,324 | - | 13 |
| ppocrv6-small-paddle | CPU | 1.25 | 6,266 | - | 38 |
| ppocrv6-medium-paddle | CPU | 4.64 | 9,146 | - | 146 |
| doctr | GPU | 0.28 | 3,468 | 2,238 | 217 |
| ppstructurev3-ppocrv6-tiny | CPU | 1.41 | 5,497 | - | 791 |
| ppstructurev3-ppocrv6-small | CPU | 2.14 | 7,580 | - | 816 |
| ppstructurev3-ppocrv6-medium | CPU | 5.62 | 13,384 | - | 923 |
| florence2-base | GPU | 3.52 | 2,593 | 1,058 | 469 |
| florence2-large | GPU | 6.42 | 3,664 | 2,232 | 1559 |
| granite-docling-258m | GPU | 82.24 | 2,267 | 2,323 | 530 |
| glm-ocr | GPU | 11.33 | 3,042 | 4,352 | 2657 |
| glm-ocr-regions | GPU | 21.75 | 7,168 | 4,891 | 2826 |
| paddleocr-vl-1.8 | GPU | 14.71 | 7,099 | 2,902 | 2099 |

Times were measured on one desktop PC with other programs running. Peak RAM is the whole process. The Paddle pipelines need much
more memory than RapidOCR with the same weights.

## 4. Per category

### Silent words %, subset

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 17.3 | 5.3 | 5.8 | 12.4 | 11.7 | 18.0 | 7.4 | 7.9 | 22.7 | 7.2 |
| ppocrv6-small-rapidocr | 14.2 | 5.6 | 4.4 | 8.6 | 8.3 | 13.6 | 7.1 | 6.9 | 9.2 | 4.7 |
| ppocrv6-medium-rapidocr | 13.0 | 4.2 | 3.5 | 5.3 | 9.5 | 13.5 | 7.2 | 6.9 | 6.9 | 2.5 |
| ppocrv6-tiny-paddle | 18.1 | 7.7 | 4.9 | 7.4 | 9.3 | 17.0 | 7.7 | 7.5 | 21.9 | 7.2 |
| ppocrv6-small-paddle | 13.8 | 5.1 | 4.0 | 3.8 | 10.0 | 12.7 | 7.6 | 6.9 | 9.3 | 4.3 |
| ppocrv6-medium-paddle | 12.2 | 6.1 | 3.8 | 2.8 | 8.7 | 12.5 | 7.3 | 6.6 | 7.1 | 1.4 |
| doctr | 7.5 | 3.9 | 4.0 | 21.3 | 68.5 | 14.8 | 9.7 | 12.5 | 10.4 | 3.9 |
| ppstructurev3-ppocrv6-tiny | 20.1 | 6.8 | 5.2 | 7.6 | 10.5 | 21.4 | 6.3 | 7.0 | 21.5 | 7.2 |
| ppstructurev3-ppocrv6-small | 13.4 | 5.3 | 4.3 | 5.1 | 10.3 | 16.6 | 5.8 | 6.7 | 9.3 | 4.3 |
| ppstructurev3-ppocrv6-medium | 13.8 | 5.6 | 4.0 | 3.9 | 8.7 | 16.1 | 5.9 | 6.4 | 7.0 | 1.4 |
| florence2-base | 8.7 | 10.9 | 9.0 | 11.9 | 6.4 | 11.8 | 8.1 | 6.0 | 7.2 | 3.6 |
| florence2-large | 6.3 | 7.4 | 10.6 | 12.7 | 10.5 | 12.7 | 6.5 | 4.9 | 6.0 | 5.4 |
| granite-docling-258m | 7.5 | 4.2 | 2.7 | 14.6 | 69.2 | 43.5 | 7.6 | 9.7 | 17.8 | 4.7 |
| glm-ocr | 3.5 | 5.3 | 4.3 | 6.3 | 0.8 | 17.0 | 4.2 | 7.6 | 1.5 | 14.0 |
| glm-ocr-regions | 5.9 | 6.4 | 3.5 | 3.7 | 2.3 | 17.7 | 4.8 | 7.2 | 1.5 | 3.9 |
| paddleocr-vl-1.8 | 3.1 | 2.8 | 3.5 | 1.6 | 0.6 | 15.7 | 4.4 | 4.1 | 1.7 | 3.2 |

### CER %, subset

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 14.4 | 14.2 | 8.6 | 12.4 | 29.3 | 23.2 | 12.5 | 4.2 | 7.0 | 1.6 |
| ppocrv6-small-rapidocr | 12.6 | 13.5 | 8.1 | 9.3 | 27.6 | 22.1 | 12.3 | 3.4 | 3.6 | 2.2 |
| ppocrv6-medium-rapidocr | 12.4 | 13.0 | 6.2 | 7.9 | 32.1 | 21.0 | 12.9 | 3.8 | 3.2 | 2.6 |
| ppocrv6-tiny-paddle | 19.7 | 12.2 | 4.5 | 7.3 | 34.3 | 20.2 | 12.2 | 3.7 | 5.9 | 2.0 |
| ppocrv6-small-paddle | 11.9 | 11.9 | 4.2 | 5.7 | 29.0 | 17.6 | 12.5 | 4.6 | 2.9 | 2.3 |
| ppocrv6-medium-paddle | 16.0 | 11.9 | 4.8 | 5.0 | 19.5 | 21.5 | 12.7 | 3.7 | 2.6 | 2.3 |
| doctr | 11.2 | 12.3 | 4.0 | 14.0 | 80.6 | 25.1 | 14.1 | 13.0 | 4.3 | 4.9 |
| ppstructurev3-ppocrv6-tiny | 21.6 | 14.1 | 4.1 | 15.2 | 33.8 | 24.7 | 9.6 | 5.1 | 5.8 | 2.0 |
| ppstructurev3-ppocrv6-small | 14.2 | 13.8 | 3.7 | 13.8 | 28.9 | 21.8 | 10.0 | 6.0 | 2.9 | 2.3 |
| ppstructurev3-ppocrv6-medium | 18.8 | 13.8 | 4.1 | 14.1 | 19.5 | 25.3 | 10.2 | 5.1 | 2.3 | 2.3 |
| florence2-base | 12.9 | 18.6 | 53.0 | 32.4 | 97.5 | 33.3 | 59.4 | 68.6 | 31.5 | 2.5 |
| florence2-large | 8.7 | 18.5 | 59.6 | 31.6 | 84.3 | 37.4 | 65.4 | 78.2 | 29.5 | 2.2 |
| granite-docling-258m | 74.0 | 33.1 | 9.5 | 224.6 | 186.1 | 209.4 | 7.8 | 14.0 | 172.7 | 2.7 |
| glm-ocr | 5.7 | 12.6 | 4.9 | 9.1 | 3.0 | 31.7 | 21.8 | 8.4 | 0.6 | 6.9 |
| glm-ocr-regions | 20.9 | 16.6 | 4.9 | 6.0 | 6.1 | 30.0 | 6.9 | 2.9 | 1.4 | 3.4 |
| paddleocr-vl-1.8 | 32.9 | 11.6 | 2.0 | 2.1 | 4.8 | 32.3 | 7.0 | 2.8 | 1.3 | 1.5 |

### Missed words %, subset

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 6.7 | 9.0 | 6.2 | 4.0 | 13.8 | 10.0 | 3.1 | 4.5 | 1.9 | 1.4 |
| ppocrv6-small-rapidocr | 5.1 | 7.8 | 7.2 | 3.3 | 15.7 | 9.2 | 2.8 | 2.8 | 1.1 | 2.9 |
| ppocrv6-medium-rapidocr | 6.7 | 7.4 | 6.2 | 2.9 | 24.0 | 9.4 | 3.2 | 2.6 | 1.3 | 4.7 |
| ppocrv6-tiny-paddle | 7.9 | 9.3 | 5.2 | 4.2 | 20.3 | 9.5 | 3.2 | 5.0 | 1.8 | 1.4 |
| ppocrv6-small-paddle | 5.9 | 6.9 | 4.7 | 2.8 | 17.1 | 10.2 | 2.9 | 3.4 | 1.0 | 1.8 |
| ppocrv6-medium-paddle | 3.5 | 6.8 | 5.3 | 2.4 | 10.6 | 9.5 | 3.7 | 2.6 | 0.9 | 4.7 |
| doctr | 3.9 | 5.6 | 5.0 | 11.4 | 4.3 | 7.7 | 4.7 | 6.8 | 1.7 | 4.7 |
| ppstructurev3-ppocrv6-tiny | 9.8 | 10.4 | 4.6 | 1.4 | 19.4 | 8.9 | 3.1 | 5.2 | 1.8 | 1.4 |
| ppstructurev3-ppocrv6-small | 7.9 | 8.1 | 4.1 | 0.9 | 17.0 | 9.9 | 3.0 | 3.3 | 1.2 | 1.8 |
| ppstructurev3-ppocrv6-medium | 5.5 | 7.3 | 4.7 | 1.1 | 10.6 | 9.3 | 3.5 | 2.5 | 0.7 | 4.7 |
| florence2-base | 2.4 | 5.8 | 40.3 | 26.5 | 67.0 | 9.8 | 44.9 | 49.9 | 20.0 | 2.5 |
| florence2-large | 3.1 | 5.7 | 43.1 | 28.9 | 9.2 | 7.6 | 46.8 | 56.8 | 16.9 | 2.5 |
| granite-docling-258m | 63.8 | 28.7 | 9.7 | 20.6 | 25.8 | 6.7 | 3.0 | 5.0 | 0.5 | 1.1 |
| glm-ocr | 4.7 | 10.1 | 5.3 | 3.0 | 2.7 | 10.0 | 17.2 | 5.6 | 0.6 | 4.3 |
| glm-ocr-regions | 3.5 | 7.1 | 5.8 | 2.0 | 1.5 | 9.1 | 2.5 | 2.8 | 0.6 | 5.4 |
| paddleocr-vl-1.8 | 3.5 | 5.6 | 3.8 | 0.2 | 1.0 | 8.4 | 1.4 | 1.5 | 0.5 | 1.8 |

### Extra words %, subset

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 5.2 | 7.6 | 3.6 | 1.8 | 6.4 | 12.7 | 9.4 | 2.8 | 3.2 | 0.6 |
| ppocrv6-small-rapidocr | 5.1 | 7.5 | 2.7 | 1.8 | 5.7 | 12.3 | 9.9 | 2.6 | 3.3 | 1.2 |
| ppocrv6-medium-rapidocr | 6.0 | 7.0 | 2.4 | 3.1 | 4.3 | 10.6 | 9.6 | 2.9 | 3.4 | 0.0 |
| ppocrv6-tiny-paddle | 9.3 | 6.8 | 2.2 | 1.7 | 9.4 | 10.0 | 9.3 | 2.8 | 2.6 | 1.2 |
| ppocrv6-small-paddle | 6.3 | 6.9 | 2.0 | 1.4 | 6.1 | 7.2 | 9.6 | 2.5 | 2.9 | 0.6 |
| ppocrv6-medium-paddle | 10.3 | 6.5 | 1.9 | 2.1 | 4.6 | 11.1 | 9.6 | 2.8 | 2.9 | 0.0 |
| doctr | 13.2 | 7.5 | 1.4 | 4.5 | 0.2 | 14.6 | 11.0 | 6.0 | 3.7 | 8.0 |
| ppstructurev3-ppocrv6-tiny | 10.2 | 8.9 | 2.0 | 8.1 | 8.3 | 11.0 | 9.2 | 3.7 | 2.8 | 1.2 |
| ppstructurev3-ppocrv6-small | 7.9 | 8.8 | 1.7 | 8.0 | 5.9 | 8.5 | 9.7 | 3.2 | 3.1 | 0.6 |
| ppstructurev3-ppocrv6-medium | 12.1 | 8.8 | 1.6 | 8.5 | 4.6 | 12.4 | 9.7 | 3.6 | 3.0 | 0.0 |
| florence2-base | 10.1 | 9.5 | 4.3 | 3.0 | 33.6 | 13.8 | 5.6 | 2.8 | 2.3 | 2.9 |
| florence2-large | 4.7 | 10.3 | 4.6 | 3.3 | 27.7 | 19.3 | 17.2 | 5.6 | 5.0 | 2.3 |
| granite-docling-258m | 13.2 | 5.7 | 0.4 | 80.6 | 51.6 | 69.3 | 5.3 | 9.4 | 69.5 | 0.0 |
| glm-ocr | 2.4 | 6.2 | 0.7 | 2.2 | 0.2 | 16.8 | 2.4 | 2.3 | 0.2 | 0.0 |
| glm-ocr-regions | 14.3 | 9.2 | 1.3 | 1.7 | 4.4 | 14.2 | 6.8 | 2.2 | 1.8 | 1.8 |
| paddleocr-vl-1.8 | 22.2 | 7.1 | 1.0 | 1.6 | 3.8 | 16.8 | 7.7 | 2.9 | 2.0 | 0.0 |

### Fields found in text %, subset

| candidate | receipts (CORD) | receipts (private photos) | invoices (FATURA) | forms (FUNSD)* |
|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 84.1 | 89.0 | 100.0 | 68.9 |
| ppocrv6-small-rapidocr | 91.6 | 92.7 | 100.0 | 78.3 |
| ppocrv6-medium-rapidocr | 86.0 | 93.9 | 100.0 | 78.3 |
| ppocrv6-tiny-paddle | 85.0 | 87.8 | 100.0 | 74.5 |
| ppocrv6-small-paddle | 92.5 | 91.5 | 100.0 | 80.2 |
| ppocrv6-medium-paddle | 90.7 | 95.1 | 100.0 | 78.3 |
| doctr | 95.3 | 91.5 | 98.5 | 80.2 |
| ppstructurev3-ppocrv6-tiny | 84.1 | 87.8 | 100.0 | 75.5 |
| ppstructurev3-ppocrv6-small | 92.5 | 91.5 | 100.0 | 80.2 |
| ppstructurev3-ppocrv6-medium | 90.7 | 95.1 | 100.0 | 79.2 |
| florence2-base | 77.6 | 67.1 | 85.1 | 55.7 |
| florence2-large | 81.3 | 81.7 | 94.0 | 61.3 |
| granite-docling-258m | 29.0 | 75.6 | 59.7 | 62.3 |
| glm-ocr | 98.1 | 95.1 | 94.0 | 84.9 |
| glm-ocr-regions | 97.2 | 93.9 | 97.0 | 82.1 |
| paddleocr-vl-1.8 | 97.2 | 84.1 | 100.0 | 84.0 |

### Amounts found in text %, subset

| candidate | receipts (CORD) | receipts (private photos) | invoices (FATURA) | forms (FUNSD)* |
|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 90.5 | 98.2 | 100.0 | 52.0 |
| ppocrv6-small-rapidocr | 94.6 | 98.2 | 100.0 | 60.0 |
| ppocrv6-medium-rapidocr | 90.5 | 98.2 | 100.0 | 64.0 |
| ppocrv6-tiny-paddle | 91.9 | 96.4 | 100.0 | 56.0 |
| ppocrv6-small-paddle | 94.6 | 98.2 | 100.0 | 60.0 |
| ppocrv6-medium-paddle | 94.6 | 98.2 | 100.0 | 64.0 |
| doctr | 98.6 | 92.9 | 100.0 | 64.0 |
| ppstructurev3-ppocrv6-tiny | 91.9 | 96.4 | 100.0 | 56.0 |
| ppstructurev3-ppocrv6-small | 94.6 | 98.2 | 100.0 | 60.0 |
| ppstructurev3-ppocrv6-medium | 94.6 | 98.2 | 100.0 | 64.0 |
| florence2-base | 85.1 | 73.2 | 94.7 | 28.0 |
| florence2-large | 89.2 | 89.3 | 94.7 | 44.0 |
| granite-docling-258m | 37.8 | 76.8 | 63.2 | 76.0 |
| glm-ocr | 100.0 | 98.2 | 100.0 | 64.0 |
| glm-ocr-regions | 97.3 | 96.4 | 100.0 | 64.0 |
| paddleocr-vl-1.8 | 100.0 | 83.9 | 100.0 | 60.0 |

The private photos have field ground truth only, so these two tables are their only scores.

### Tables: TEDS, subset

| candidate | tables (PubTabNet) | tables (TabRecSet) | letters (OmniDocBench)* | books (OmniDocBench)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | - |
| ppocrv6-small-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | - |
| ppocrv6-medium-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | - |
| ppocrv6-tiny-paddle | 0.000 | 0.000 | 0.000 | 0.000 | - |
| ppocrv6-small-paddle | 0.000 | 0.000 | 0.000 | 0.000 | - |
| ppocrv6-medium-paddle | 0.000 | 0.000 | 0.000 | 0.000 | - |
| doctr | 0.516 | 0.533 | 0.606 | 0.223 | 0.000 |
| ppstructurev3-ppocrv6-tiny | 0.840 | 0.751 | 0.892 | 0.496 | 0.000 |
| ppstructurev3-ppocrv6-small | 0.856 | 0.758 | 0.890 | 0.496 | 0.000 |
| ppstructurev3-ppocrv6-medium | 0.857 | 0.764 | 0.889 | 0.496 | 0.000 |
| florence2-base | 0.000 | 0.000 | 0.000 | 0.000 | - |
| florence2-large | 0.000 | 0.000 | 0.000 | 0.000 | - |
| granite-docling-258m | 0.580 | 0.426 | 0.855 | 0.399 | - |
| glm-ocr | 0.374 | 0.331 | 0.295 | 0.000 | - |
| glm-ocr-regions | 0.875 | 0.666 | 0.990 | 0.972 | 0.000 |
| paddleocr-vl-1.8 | 0.932 | 0.780 | 0.931 | 0.997 | 0.000 |

### Tables: silent cells %, subset

| candidate | tables (PubTabNet) | tables (TabRecSet) | letters (OmniDocBench)* | books (OmniDocBench)* |
|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 0.0 | 0.0 | 0.0 | 0.0 |
| ppocrv6-small-rapidocr | 0.0 | 0.0 | 0.0 | 0.0 |
| ppocrv6-medium-rapidocr | 0.0 | 0.0 | 0.0 | 0.0 |
| ppocrv6-tiny-paddle | 0.0 | 0.0 | 0.0 | 0.0 |
| ppocrv6-small-paddle | 0.0 | 0.0 | 0.0 | 0.0 |
| ppocrv6-medium-paddle | 0.0 | 0.0 | 0.0 | 0.0 |
| doctr | 25.1 | 52.5 | 24.6 | 42.5 |
| ppstructurev3-ppocrv6-tiny | 19.5 | 38.2 | 15.4 | 34.2 |
| ppstructurev3-ppocrv6-small | 19.4 | 33.7 | 15.6 | 34.2 |
| ppstructurev3-ppocrv6-medium | 19.0 | 31.3 | 15.9 | 34.2 |
| florence2-base | 0.0 | 0.0 | 0.0 | 0.0 |
| florence2-large | 0.0 | 0.0 | 0.0 | 0.0 |
| granite-docling-258m | 7.9 | 6.9 | 6.2 | 28.8 |
| glm-ocr | 3.9 | 2.7 | 24.9 | 0.0 |
| glm-ocr-regions | 15.7 | 15.5 | 9.0 | 6.8 |
| paddleocr-vl-1.8 | 8.2 | 23.9 | 5.0 | 4.1 |

Where a reader has 0.000 TEDS and 0.0 silent cells, it returned no tables there; its cells are not correct, just absent.

### The ten fast candidates on all dev pages

Silent words %:

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 18.0 | 6.5 | 5.3 | 13.0 | 8.4 | 22.0 | 8.1 | 7.3 | 20.2 | 7.1 |
| ppocrv6-small-rapidocr | 13.3 | 5.1 | 4.1 | 8.9 | 6.6 | 17.6 | 7.5 | 6.2 | 9.0 | 5.1 |
| ppocrv6-medium-rapidocr | 12.4 | 5.3 | 3.9 | 8.6 | 8.1 | 16.0 | 7.3 | 6.1 | 6.6 | 4.1 |
| ppocrv6-tiny-paddle | 16.8 | 8.4 | 4.7 | 9.0 | 10.5 | 20.4 | 8.1 | 7.1 | 19.8 | 6.8 |
| ppocrv6-small-paddle | 12.5 | 5.6 | 3.6 | 3.8 | 9.0 | 16.4 | 7.7 | 6.2 | 9.1 | 4.8 |
| ppocrv6-medium-paddle | 11.2 | 6.4 | 3.6 | 3.2 | 6.6 | 15.0 | 7.6 | 6.0 | 5.6 | 3.8 |
| doctr | 7.6 | 3.6 | 4.8 | 26.0 | 68.8 | 18.5 | 12.1 | 11.6 | 11.2 | 9.8 |
| ppstructurev3-ppocrv6-tiny | 17.1 | 7.7 | 5.5 | 7.5 | 12.2 | 21.9 | 7.6 | 6.7 | 19.6 | 6.7 |
| ppstructurev3-ppocrv6-small | 10.9 | 5.5 | 4.3 | 4.1 | 8.7 | 17.6 | 7.2 | 5.9 | 9.1 | 4.6 |
| ppstructurev3-ppocrv6-medium | 11.0 | 6.2 | 4.5 | 3.4 | 6.6 | 16.3 | 7.0 | 5.7 | 6.1 | 3.7 |

CER %:

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 15.2 | 13.7 | 8.6 | 14.4 | 23.9 | 22.4 | 7.9 | 7.4 | 6.3 | 3.7 |
| ppocrv6-small-rapidocr | 13.2 | 13.0 | 7.6 | 12.4 | 21.8 | 19.4 | 7.9 | 6.7 | 3.7 | 3.2 |
| ppocrv6-medium-rapidocr | 17.7 | 12.8 | 8.1 | 12.2 | 22.0 | 18.6 | 7.9 | 7.4 | 3.4 | 3.3 |
| ppocrv6-tiny-paddle | 20.2 | 12.2 | 5.8 | 9.5 | 36.3 | 19.7 | 7.7 | 8.0 | 5.6 | 3.8 |
| ppocrv6-small-paddle | 13.5 | 11.9 | 5.9 | 6.5 | 29.2 | 17.4 | 7.8 | 7.2 | 3.6 | 3.0 |
| ppocrv6-medium-paddle | 19.6 | 12.1 | 6.1 | 6.4 | 25.7 | 17.5 | 7.8 | 7.5 | 16.9 | 3.4 |
| doctr | 11.1 | 12.3 | 7.1 | 12.6 | 81.0 | 19.9 | 11.1 | 13.4 | 5.9 | 5.5 |
| ppstructurev3-ppocrv6-tiny | 23.4 | 13.1 | 7.6 | 5.9 | 33.7 | 23.7 | 6.5 | 7.2 | 5.6 | 3.6 |
| ppstructurev3-ppocrv6-small | 16.8 | 12.6 | 7.8 | 4.8 | 27.6 | 21.2 | 6.7 | 6.5 | 3.8 | 2.9 |
| ppstructurev3-ppocrv6-medium | 22.1 | 12.8 | 8.0 | 4.5 | 24.4 | 21.4 | 6.7 | 6.7 | 9.4 | 3.2 |

Missed words %:

| candidate | receipts (CORD) | invoices (FATURA) | letters (DocLayNet) | tables (PubTabNet) | hard photos (SmartDoc) | forms (FUNSD)* | letters (OmniDocBench)* | books (OmniDocBench)* | newspapers (BLN600)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 7.0 | 9.3 | 6.1 | 5.0 | 12.0 | 13.0 | 3.3 | 3.2 | 2.5 | 3.9 |
| ppocrv6-small-rapidocr | 6.5 | 8.1 | 6.4 | 4.5 | 12.2 | 12.4 | 3.0 | 2.3 | 1.8 | 3.3 |
| ppocrv6-medium-rapidocr | 6.5 | 8.2 | 6.2 | 4.3 | 14.1 | 12.5 | 3.1 | 2.1 | 1.9 | 3.8 |
| ppocrv6-tiny-paddle | 7.7 | 9.6 | 5.7 | 6.0 | 19.2 | 13.5 | 3.4 | 3.6 | 2.7 | 5.3 |
| ppocrv6-small-paddle | 6.7 | 7.9 | 5.6 | 3.9 | 16.6 | 12.5 | 3.1 | 2.6 | 2.2 | 3.3 |
| ppocrv6-medium-paddle | 5.7 | 7.5 | 5.4 | 3.6 | 17.9 | 12.3 | 3.3 | 2.3 | 15.1 | 4.2 |
| doctr | 3.9 | 5.8 | 5.2 | 7.2 | 4.4 | 10.5 | 4.3 | 8.3 | 3.0 | 5.2 |
| ppstructurev3-ppocrv6-tiny | 9.4 | 10.3 | 5.6 | 1.8 | 16.4 | 13.2 | 3.2 | 3.4 | 2.7 | 5.3 |
| ppstructurev3-ppocrv6-small | 8.8 | 8.2 | 5.6 | 1.3 | 15.5 | 12.7 | 3.0 | 2.3 | 2.4 | 3.3 |
| ppstructurev3-ppocrv6-medium | 7.3 | 8.2 | 5.2 | 0.9 | 17.1 | 12.4 | 3.2 | 2.1 | 7.8 | 4.2 |

Fields found in text %:

| candidate | receipts (CORD) | receipts (private photos) | invoices (FATURA) | forms (FUNSD)* |
|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 86.2 | 88.3 | 99.0 | 64.2 |
| ppocrv6-small-rapidocr | 92.8 | 91.5 | 99.0 | 75.6 |
| ppocrv6-medium-rapidocr | 92.2 | 92.6 | 99.3 | 77.8 |
| ppocrv6-tiny-paddle | 88.8 | 87.2 | 99.3 | 67.3 |
| ppocrv6-small-paddle | 94.5 | 90.4 | 99.3 | 76.4 |
| ppocrv6-medium-paddle | 96.0 | 93.6 | 99.3 | 77.8 |
| doctr | 95.8 | 86.2 | 99.0 | 76.2 |
| ppstructurev3-ppocrv6-tiny | 88.2 | 87.2 | 100.0 | 68.5 |
| ppstructurev3-ppocrv6-small | 94.5 | 90.4 | 100.0 | 77.3 |
| ppstructurev3-ppocrv6-medium | 95.8 | 93.6 | 99.7 | 79.4 |

Tables, TEDS:

| candidate | tables (PubTabNet) | tables (TabRecSet) | letters (OmniDocBench)* | books (OmniDocBench)* | screenshots (OmniDocBench)* |
|---|---|---|---|---|---|
| ppocrv6-tiny-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppocrv6-small-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppocrv6-medium-rapidocr | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppocrv6-tiny-paddle | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppocrv6-small-paddle | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppocrv6-medium-paddle | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| doctr | 0.583 | 0.489 | 0.467 | 0.433 | 0.053 |
| ppstructurev3-ppocrv6-tiny | 0.900 | 0.702 | 0.754 | 0.668 | 0.333 |
| ppstructurev3-ppocrv6-small | 0.919 | 0.709 | 0.758 | 0.669 | 0.333 |
| ppstructurev3-ppocrv6-medium | 0.922 | 0.711 | 0.762 | 0.670 | 0.333 |

### D7: GLM-OCR, whole page against regions

Silent words over all 99 subset pages with text ground truth decide, as the orchestrator set it. A tie goes to the mode
with more fields found on receipts.

| | whole page (`glm-ocr`) | regions (`glm-ocr-regions`) |
|---|---|---|
| **silent words, all pages** | **1,210 of 26,928 (4.49%)** | **1,214 of 26,928 (4.51%)** |
| public / evaluation-only* | 3.12% / 5.61% | 3.27% / 5.52% |
| **fields found on receipts (CORD and private)** | **183 of 189** | **181 of 189** |
| private photos: fields / amounts found | 78 of 82 (95.1%) / 55 of 56 (98.2%) | 77 of 82 (93.9%) / 54 of 56 (96.4%) |
| missed words, all pages | 6.31% | 3.07% |
| extra words, public / evaluation-only* | 1.1% / 3.0% | 3.5% / 4.6% |
| TEDS, public / evaluation-only* | 0.353 / 0.177 | 0.771 / 0.702 |
| seconds per page | 11.3 | 21.8 |

- **It is a tie.** Four words in 26,928 is chance: resampling the pages gives a difference between -0.7 and +0.7 points.
  The tie-break is thin too (two fields). Both steps of the rule point to whole page.
- **Regions are better at** tables (silent words on PubTabNet 3.7% against 6.3%), DocLayNet letters (3.5% against
  4.3%) and not missing text.
- **Whole page is better at** receipts (CORD: 3.5% against 5.9%, extra words 2.4% against 14.3%), invoices (5.3% against
  6.4%) and hard phone photos (0.8% against 2.3%).
- PaddleOCR-VL is ahead of both GLM-OCR modes on silent words (3.32% over the same pages) and on tables.

## 5. What the numbers say

- **The heavy path is clearly ahead on public data.** Silent words are 2.0% (PaddleOCR-VL) and 3.1% (GLM-OCR); the
  best fast reader has 6.0%. On hard phone photos the gap is largest: 0.6% and 0.8% against 8% or more.
- **Wrong words are still rarely marked as doubtful.** Of its wrong words, PaddleOCR-VL flags 13%, GLM-OCR 6%, and
  PP-StructureV3 small 24% (full set). E3 will need the `verify` stage whichever model wins.
- **Tables:** PaddleOCR-VL 0.86, PP-StructureV3 0.80 to 0.81 whatever the text model. Plain PP-OCRv6 returns none.
- **PP-OCRv6 medium can return an empty page without warning.** With Paddle's own settings it read nothing on 7 of
  the 45 BLN600 dev pages (small scans). The cause is the size it gives the detection model: with the short side
  scaled to 736 pixels, RapidOCR's default, it finds the text. The setting was left as documented (E20). The engine
  should use the 736 rule.
- **docTR fails on hard phone photos:** 68.5% silent words, 80.6% CER.
- **Florence-2 reads only part of dense pages:** it misses 24% (large) and 47% (base) of words.
- **PP-StructureV3's CER on PubTabNet** looks worse than plain PP-OCRv6's in the subset (13.8% against 5.7%) because
  of two tables it split wrongly. On all pages it is better.
- **"Silent numbers" on the evaluation-only sets** is high for every reader, because every token with a digit counts:
  formula indices, citation marks, form codes. Use the public figure.
- **"KV accuracy" is 0%** for all candidates, since none returns fields. "Fields found" replaces it for now.

## 6. Finalist proposal

Dev results only; the held-out run decides (E2).

| path | finalist | why |
|---|---|---|
| fast | `ppstructurev3-ppocrv6-small` | The only fast family with usable tables (TEDS 0.83 on all dev pages), 96.1% of fields found, 6.4% silent words, 2.1 s/page on the CPU |
| fast | `ppocrv6-small-rapidocr` | Same text model, but 32 MB of models and 1 GB of RAM, 1.3 s/page. The only one of the two that could run in a browser as it is. No empty pages |
| heavy | `paddleocr-vl-1.8` | Fewest silent words (2.0%), lowest CER (4.5%), best tables (TEDS 0.86). Reads text outside its regions (E32) |
| heavy | `glm-ocr` | The better heavy reader on receipts and forms, where PaddleOCR-VL is weak: 95.1% of fields and 98.2% of amounts on the private photos. 3.1% silent words. Whole-page mode (D7) |

**Why not the others**
- **PP-StructureV3 medium:** slightly fewer silent words (5.5% against 6.4% on all dev pages), but 2.6 times slower,
  13.4 GB of RAM, and the empty-page problem.
- **Tiny models:** 1 to 2.5 points more silent words (subset) and about 6 points fewer fields on CORD receipts (all dev
  pages).
- **docTR:** fast and good on clean pages, unusable on hard photos.
- **Granite-Docling:** loops on a quarter of the pages, 31.5% silent words, 82 s/page.
- **`glm-ocr-regions`:** as many silent words as `glm-ocr`, fewer receipt fields, twice the time. It is the better
  GLM-OCR mode for tables, but PaddleOCR-VL is better still.
- **Florence-2:** misses too much text.

**Risks to know before deciding**
- PP-StructureV3 small needs 816 MB of models and peaked at 7.6 GB of RAM here. That is a desktop reader, not a
  browser one; most of its models would have to shrink or go.
- PaddleOCR-VL's results on the private receipts stay weak (84.1% of fields, 83.9% of amounts), also with E32.
- The two heavy finalists fail in opposite places. If held-out shows the same, a reader chosen by document type is
  worth considering.
- 10 pages per dataset is little. The held-out set has 30 (PubTabNet 40).

### D7: decided

The orchestrator asked for a region mode of GLM-OCR and for E32 in both region readers. The heavy finalists are
`paddleocr-vl-1.8` plus the GLM-OCR mode with fewer silent errors, on a tie the one with more receipt fields. That is
`glm-ocr`, the whole-page mode. Numbers: end of section 4.

## 7. Held-out run: prepared, not started

```
py -3.14 research\bakeoff\heldout.py --heldout-scoring-run --only ppstructurev3-ppocrv6-small,ppocrv6-small-rapidocr,glm-ocr,paddleocr-vl-1.8 --private-dir <your photo folder>
```

- Add `--dry-run` first to see the page count and time without reading anything. The dry run was done: 340 public
  pages, about 3.3 hours. The held-out private photos come on top.
- Without `--heldout-scoring-run` the script refuses to start (E31). It was tested on two development pages
  relabelled in a copy, never on a held-out page.
- It writes one zip, `heldout-results-<date>.zip`, with totals only. Never open or send the `heldout` folder next to it.
- The command is the same as before D7, because GLM-OCR stays in whole-page mode. The held-out pages should be read once.

## 8. Also fixed

- `test_zip64_members_beyond_4gb_over_http_ranges` passes on Windows and no longer writes about 33 GB of
  temporary files.
- The `no-any-return` and `kmeans` typing warnings in `research/readers/ppstructurev3/reader.py` are gone. With older
  OpenCV type stubs, `_common/paddle_onnx.py` still gives two warnings of the same kind (not in this task).

New since part 1b: the PP-DocLayoutV4 weights (Apache-2.0, pinned commit, 137 MB) and SciPy 1.18.1 (BSD-3-Clause; its
wheel contains GCC's runtime library under GPL-3.0 with the runtime exception, as NumPy's does). SciPy is needed by
the layout model's clean-up code in transformers.

New with D7, all in the environment of the transformers readers: ONNX Runtime 1.32.0, OpenCV 5.1.0.95 (headless), pyclipper
1.4.0 and PyYAML 6.0.4, for PP-OCRv6 small. The bake-off already used all four and its weights in other readers.

## 9. Checks

| check | result |
|---|---|
| `research/eval`: `python -m pytest -q`, Python 3.14, Windows | 253 passed, 3 skipped |
| `research/readers`: `python -m pytest -q tests`, Python 3.14 | 48 passed, 4 skipped (they need packages of the reader environments) |
| the same in Python 3.13 with NumPy and OpenCV | 51 passed, 1 skipped |
| `ruff check --config research/eval/pyproject.toml research/readers research/bakeoff research/eval eval/*.py` | all passed |
| `mypy --config-file research/eval/pyproject.toml -p iris_eval` / `eval/*.py` | no issues (47 / 7 files) |
| `mypy --strict` on each reader, the `_common` modules and the bake-off scripts (third-party imports unchecked) | no issues (15 files) |
| `prepare` for FATURA, DocLayNet and OmniDocBench | splits match the frozen ones |
| read through the kit: part 2, 2 x 120 pages; D7, 2 x 120 pages | no failures; same pages for all heavy readers |
| every candidate re-scored with the final code | 16 of 16 |
| `cut_repetition` against PaddleX's own function, 20,000 random texts | no difference |
| `heldout.py --dry-run` on the real index | 340 public pages, the four finalists; nothing read |

Re-preparing the three datasets also rewrote their held-out ground-truth files, as `prepare` always does. Nobody opened
them, and all findings come from dev pages.

**Not checked**
- The held-out run itself, and how many private photos it adds.
- Anything on Linux: tests, types and readings were run on Windows only.
- Reading times on an idle PC. Other programs were using the GPU during the re-reads.
- Whether the repeated text from E32 can be merged safely.
