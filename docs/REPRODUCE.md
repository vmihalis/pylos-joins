# Reproducing the Pylos experiments

Run commands from the repository root on Linux with Python 3.12. The [requirements](../requirements.txt) pin the packages used for testing. Use standard Python without optimization so the original assertions run. The default checks require no network connection.

## Results without third-party images

```sh
python3 -B verify.py
python3 -B live/audit/check.py
```

The first command checks hashes, reconstructs both rounds of decisions, verifies coverage of the display search and recomputes the control scores from saved proposals. Each printed pair gives the exact answer count followed by the number of false accepts on absent trials. P denotes photos and E denotes simulated edges. The second command independently recounts the pilot responses. Neither reruns model inference. Internal execution names were removed from the answer files. The predictions and the pre-inference locks are unchanged. The external simulation generator was outside the original lock.

With the packages installed, run the tests and regenerate the local explorer.

```sh
mkdir -p output
python -m pytest -q
python live/pilot/show.py output/explorer.html
cmp output/explorer.html docs/explorer.html
```

## Source material for pixel-level reproduction

Download the [publisher's edition](https://lockwoodpressonline.com/index.php/ebooks/catalog/book/94) separately if the applicable terms allow the intended use. Use the following filenames and SHA-256 values.

| Local file | Source | SHA-256 |
|---|---|---|
| inputs/editions/vol1.pdf | [Part 1](https://lockwoodpressonline.com/index.php/ebooks/catalog/download/94/180/4776?inline=1) | 9837b1b9c0d979d7a86acf65c635dbdc2fd583503bb1a0245d7268f3aac80b01 |
| inputs/editions/vol2.pdf | [Part 2](https://lockwoodpressonline.com/index.php/ebooks/catalog/download/94/180/4777?inline=1) | ef3e1661a986c23b9a93c4c8b3a3f1c368c26ccc6ca33a370f9c6f18b759ab39 |

Use the five filenames in [sources.csv](../next/control/sources.csv) under `inputs/unpacked/`. See [credits](CREDITS.txt). For the display and bridge screens place the [six group views](DISPLAY-CREDITS.md) in the listed subfolders of `inputs/live/` and the [two extra references](CLOSEUP-CREDITS.md) under `inputs/live/incoming/` and `inputs/live/commons/` as indicated. The amended Clutario file belongs under `inputs/live/revision/`.

The [historic image index](../live/photos.csv) contains additional exploratory sources and original internal credit-record paths. The credits here cover the thirteen inputs used by the final screens. The [amendment](../live/revision-source.csv) supersedes the earlier Clutario version. [Plate IDs](../research/scans/plates.csv) are in zero-based row order after the header. A changed image encoding will fail a hash check. Record a new analysis separately if the original bytes are unavailable.

## Rebuild panels and diagnostic results

Use new output folders for each panel build. Keep the regenerated photo panels outside version control.

```sh
mkdir -p output
python live/pilot/bench.py inputs/editions inputs/unpacked output/pilot
python live/pilot/reorder.py inputs/editions inputs/unpacked output/repeat
cmp output/pilot/lock.json live/pilot/lock.json
cmp output/repeat/lock.json live/pilot/repeat/lock.json
python live/jo/check.py inputs/editions/vol1.pdf > output/jo.json
cmp output/jo.json live/jo/results.json
python live/control_recall.py inputs/live inputs/editions inputs/unpacked > output/controls.json
cmp output/controls.json live/control-recall.json
python live/bridge.py inputs/live inputs/unpacked > output/bridge.json
cmp output/bridge.json live/bridge-results.json
```

The [two-face procedure](../live/geometry/README.md) and [sensitivity analysis](../live/geometry/sensitivity.md) write their metric exports inside the repository. Use a disposable checkout for those runs.

## Larger searches

```sh
python live/pairs.py inputs/editions output/pairs --jobs 3
python live/rebuild.py inputs/editions inputs/live --jobs 3
```

The first command screens all 667,590 unordered pairs of catalogue illustrations for repeated surfaces. Its saved export contains batch sizes, maximum inliers and qualifying hits. The second reconstructs the six-photo search in a fresh local database, using the reference matcher throughout. Keep this photo tree separate from any historical display database. Repeating the same command resumes the work. Full runs may take considerable time.

[revision.json](../live/recovery/revision.json) stores one winning window per illustration and display pair. Each row contains the plate index, photo filename, window bounds as a JSON string, geometric inliers, mutual matches, plate coverage and window coverage. Coverage is the inlier hull area divided by the corresponding image area. The 34 overlapping windows consist of nine half-size and 25 third-size crops. They are correlated observations. The best window favors qualifying results before comparing inlier counts.

During the original run an optional AVX-512F prefilter accelerated the final 82,450 comparisons. A [matcher check](../live/screen-check.json) agreed on 178 cases. A [spot check](../live/display-verification.json) agreed on 1,020 comparisons from five catalogue indices. We have not repeated the entire regional search independently. Treat the geometry and retrieval tests as exploratory. Unlabelled regions cannot establish a false-positive rate.
