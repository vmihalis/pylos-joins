# Jo 438 and Xn 590 · Ruling check · 13 December 2026

**The rulings alone leave both readings open.** Under the additional assumption that the small piece once covered the bright interior patch, lines 14–15 are the stronger lead. The plate does not establish this assumption. A different location or no surviving contact remains possible.

## What is measurable

[LiBER](https://liber.cnr.it/tablet/view/5077) assigns the fragment's two rows to 13–14. [PON IV pp. 266–268](https://lockwoodpressonline.com/index.php/ebooks/catalog/download/94/180/4776?inline=1#page=343) assigns them to 14–15. See [source comparison](../epigraphy.md). The dispute affects which gold entry contains *ki*. The extraction uses embedded images 1129 and 1135, without their page positions.

- The printed images have approximately 7.87 pixels/mm each. This is layout scale. The tablet and fragment images are 86.2 × 232.0 and 16.0 × 13.9 mm on the page, versus nominal object dimensions 83 × 232 and 16 × 13 mm.
- In zero-based pixels, a horizontal dark line crosses Xn 590 at y=37 with slope −0.010. A second candidate at y=105 sits four pixels from the bottom. Excluding a six-pixel rim drops the best contrast score in that window from 12.75 to 2.07 while the first stays at 17.15. Reoptimizing the second slope changes it from −0.045 to +0.145, so the two scores reflect different fitted traces. Exclusion removes much of the observation itself. The apparent 68 px pitch is unreliable.
- On the right of Jo 438 at x=484.5, the separators below rows 12–16 lie at y=742, 807, 878, 948 and 1020. The spacing below the two disputed dividers is 71 and 70 px, effectively tied under scale uncertainty. Both dividers have slope +0.010 there, requiring roughly 1.15° rotation of the loose piece. To index them, we counted up from the long line above the lower margin using the published 28 rows. The result file lists all 17 selected lines from 12 through 28. Trace selection and numbering are exploratory.
- Near the damaged left side, fitting over different column ranges projects the two separators to y=803–823 and y=873–913 at x=143. Some left traces are weak. Straight-line extrapolation across a bent or interrupted ruling can move predictions by tens of pixels.

## Conditional location check

A nearly white connected region surrounds (143,906). Its 3,866 pixels at grayscale ≥245 span x=84–169 and y=851–958. We aligned the divider of Xn 590 to each candidate ruling and measured how much of the **bright region** falls inside the projected outline. This is neither contact area nor probability.

| Row pair | Median coverage | Range |
|---|---:|---:|
| 12–13, adjacent control | 0% | 0–0% |
| 13–14, LiBER | 9% | 0–34% |
| 14–15, PON IV | 89% | 71–97% |
| 15–16, adjacent control | 19% | 2–32% |

Each range covers 540 combinations of four trace windows, two of which overlap, thresholds 230/245/250, shifts −30 to +30 px in 15 px steps about x=143, rotations −3/0/+3° relative to local alignment and scales 0.95/1/1.05. These are sensitivity checks on one image. The patch and windows were selected after inspecting the data. A piece spanning a bright area can overlap sound material elsewhere, and a piece lying over surviving core might cover no bright area. Background cleanup, bevel and fracture depth are unknown. None of these placements establishes a join.

**Next discriminant.** Check whether an independent view confirms the extent and depth of the left-hand loss relative to intact text. Compare the two predicted levels against preserved ruling ends and matching break surfaces. A pose requiring two intact surfaces to occupy the same space fails. Until then keep both transcription alternatives and abstention.

## Reproduce

Use the [publisher PDF](https://lockwoodpressonline.com/index.php/ebooks/catalog/download/94/180/4776?inline=1) for private research under the [conditions and hashes](../../docs/REPRODUCE.md). From this directory run `python -B check.py /path/to/vol1.pdf`. Compare stdout with results.json. Python 3.12.16, PyMuPDF 1.26.6, Pillow 13.0.0, NumPy 2.3.5 and SciPy 1.17.0 were used. The script verifies the PDF hash and finds the strongest straight dark trough per seeded window by clipped difference of Gaussian responses. Images remain in memory.
