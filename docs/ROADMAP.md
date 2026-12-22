# Roadmap

Updated 22 Dec 2026. Target: v1.0, a photo or scan of any printed English document in, structured output with a flag on
anything uncertain out, in the browser and as a local service. Handwriting and other languages come after v1.0.
Dates are estimates, reviewed at the end of each milestone; the owner is told when one moves by more than a week.

| # | Milestone | What gets built | Owner needed for | Estimated finish |
|---|---|---|---|---|
| M1 | Measure first | Evaluation harness, data pack, model bake-off, held-out test, model choice (E33). | Done | **Done, 22 Dec 2026** |
| M2 | Engine core | TypeScript engine: document model, swappable stages, JSON and Markdown export; PP-OCRv6 small on ONNX Runtime (Node); command line; harness scores from day one, matching the research reader. | Milestone approval | ~18 Jan 2027 |
| M3 | Read it right, never silent | Image preparation (crop, deskew, dewarp, lighting) and a photo-quality check with a retake prompt; calibrated confidence; format and arithmetic checks; flags. | Phone photos to test | ~8 Feb 2027 |
| M4 | Structure | Layout, reading order, tables and key-values with PP-StructureV3's models; slimmer versions for the browser. | Review of sample outputs | ~8 Mar 2027 |
| M5 | In the browser | onnxruntime-web (WebGPU, WASM fallback), model download and caching, a simple demo page. | Live phone test | ~29 Mar 2027 |
| M6 | Local service | Local HTTP service with the full structure models. | Live PC test | ~12 Apr 2027 |
| M7 | v1.0 | Final held-out evaluation, packaging, release notes, published release; SplitLah adapter. | Release approval | ~26 Apr 2027 |

## Assumptions
- About one work order every one to two days; the owner replies within about a day.
- About a week lost over Christmas and New Year.

## Risks
- Hard photos (crumpled, faded, low light) may need more than one round in M3.
- Receipts: PP-OCRv6 small leaves 8.8% of words wrong without a flag on held-out receipts (E33). M3's checks are measured
  against that number.
- PP-StructureV3's models need about 800 MB and several GB of memory as they are; the browser may get a lighter structure
  step than the local service.
- Phone speed on mid-range phones with WebGPU.
