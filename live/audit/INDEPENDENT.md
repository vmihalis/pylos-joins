# Independent scoring check for Pylos pilot A

Run `python3 live/audit/check.py` from the project root. The program uses only the Python standard library. I read the plan, benchmark source, key, OpenCV measurements, lock and response file. I used no images, benchmark imports or other experimental results.

## Exact decisions

Each row counts all trials. The three positive columns distinguish choosing the right mate, declining a present mate and choosing a different candidate. The final two columns count absent trials.

| Task | Arm | Exact | Right mate | Declined mate | Wrong mate | False acceptance | Correct rejection |
|---|---|---:|---:|---:|---:|---:|---:|
| Photo | OpenCV | 10/10 | 5 | 0 | 0 | 0 | 5 |
| Photo | Pixels | 10/10 | 5 | 0 | 0 | 0 | 5 |
| Photo | Assisted | 10/10 | 5 | 0 | 0 | 0 | 5 |
| Synthetic | OpenCV | 16/24 | 9 | 2 | 1 | 5 | 7 |
| Synthetic | Pixels | 10/24 | 10 | 0 | 2 | 12 | 0 |
| Synthetic | Assisted | 12/24 | 10 | 1 | 1 | 10 | 2 |

OpenCV's higher synthetic total came from correctly rejecting seven absent cases. Both agent arms found one more present mate than OpenCV. Always declining would score 12/24 on these deliberately balanced cases. The mixed subset gave OpenCV, pixels and assisted 9, 5 and 5 correct out of 12. The shift subset gave 7, 5 and 7 out of 12.

## Paired outcomes

All three photo comparisons had ten jointly correct decisions. Synthetic counts follow. Two wrong answers count as a tie even when the letters differ.

| First arm | Second arm | First alone correct | Second alone correct | Both correct | Both wrong |
|---|---|---:|---:|---:|---:|
| OpenCV | Pixels | 8 | 2 | 8 | 6 |
| OpenCV | Assisted | 5 | 1 | 11 | 7 |
| Pixels | Assisted | 1 | 3 | 9 | 11 |

The assisted answer departed from OpenCV on six synthetic trials. It recovered E08 and introduced false acceptances on E10, E12, E14, E18 and E23. These are observed differences between recorded decisions. The two agents ran separately, so one cannot attribute every change to the measurements.

## Integrity and scope

- SHA-256 matched all four readable entries in the lock (`PLAN.md`, `bench.py`, `keys.json`, `opencv.json`). All 34 OpenCV picks reproduce from the stored measurements and stated thresholds. The underlying measurement calculations and eleven image digests were outside scope. The external synthetic generator was absent from the lock.
- The two agent records each contain exactly 10 photo and 24 synthetic valid letters. I assigned each string in increasing numerical trial order. No missing or invalid replies were observed. A compact string alone cannot establish transcription accuracy. The answer file is outside the original lock. Its observed SHA-256 was `3936863e3d803d6daa320d6ed351bc210f06cf7bd7a503422b7c03b3d3d71b6c`. The lock's observed SHA-256 was `be1ddc37a7bccdcb01fe11777a8c47f8320a8ecb89629d8e6939ca17c5cd3fa9`. Neither observation proves when the files were created.
- All photo labels agree with the benchmark's assigned catalogue references. I could not independently authenticate those assignments or exclude alternate valid mates among the distractors. Each of five query digests appears once with and once without a mate. T1 and T2 share one target, leaving four target objects. Forty candidate slots have 26 distinct candidate digests. Repeated views and paired lineups can provide clues across trials. No positive photo target occupies D.
- The synthetic set has 24 distinct query IDs and 120 distinct recorded tile hashes. Both regimes have six present and six absent cases. Distinct digests cannot rule out related underlying shapes. The key lacks the original candidate and partner IDs needed to independently rederive the synthetic labels.
- Prior project familiarity, a shared workspace and the absence of independently verifiable access logs leave possible leakage unresolved. Assistance includes the OpenCV recommendation by design. These development trials measure photo retrieval and normalized simulated contours separately. Neither task establishes a real fragment join or supports a forecast.
