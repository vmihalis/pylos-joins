# Rear registration stress test • Un 6 and Xn 1439

**Among the eight frozen front proposals, the reverse consistently favors proposal 2 (x = 59.5 mm) over proposal 1 (x = 41 mm).** Its lead over the nearest competitor ranges from 0.021 to 0.131 nominal mm, approximately 0.16–1.04 source pixels. Small average differences can be measured across many columns, but physical precision at this level is unsupported.

| Rear settings | Cases | Rank of front winner | Front winner's rear mean absolute gap |
|---|---:|---:|---:|
| Both thresholds 210, no offset | 1 | 3 | 2.257 mm |
| Both thresholds 210, all offsets | 49 | 2–3 | 1.582–3.009 mm |
| All threshold pairs and offsets | 441 | 2–5 | 1.495–3.224 mm |

Each displacement in the common oriented crop frame was identical for all eight poses. The grid spans ±0.75 mm per axis in 0.25 mm steps, positive right and down. At roughly eight pixels/mm, the six-pixel maximum per axis is a stress scenario motivated by front-to-reverse raster size differences of 7 × 0 and 6 × 15 pixels. Those differences could reflect tilt, scale, illumination or true outline variation. They do not identify registration error. Each reverse mask independently used thresholds 170, 210 or 240. All rows retained at least 24 mm of sampled support. No pose, angle, scale or orientation was re-estimated.

Proposal 2 led proposal 1 by 0.051–0.153 mm in every setting. This stability concerns a restricted shortlist. An existing +8 mm control outside it already scored 2.152 mm at the original settings, better than proposal 2 at 2.178 mm. The 441 settings reuse the same images. They supply neither independent trials nor a probability of physical contact. Unmodelled depth, wear and missing material remain possible.

From the project root, run `python -B live/geometry/sensitivity.py inputs/editions/vol1.pdf`. The script checks the existing lock, verifies all 24 unshifted same-threshold pose results, and writes sensitivity.csv in original shortlist order with one row per setting. Two runs reproduced SHA-256 `78b34d74db6ca36978cf939b01fe267d1296f649ff38e5698935aac02cd4b807`.
