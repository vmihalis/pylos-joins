# Pylos joins

Can photographs of Mycenaean Linear B tablets from Pylos reveal two fragments of the same broken tablet? We tested image retrieval, simulated fracture matching and the geometry of two published placements.

**No new physical join was verified.** The clearest result was a failure mode. Each method recognized familiar objects, yet all three sometimes accepted unrelated simulated edges when the true mate was missing. A convincing visual match alone gives us too little evidence to place a fragment.

[Explore the simulated trials offline](docs/explorer.html) · [Reproduce the analysis](docs/REPRODUCE.md) · [Read the source comparison](live/epigraphy.md)

## What the methods got right

Each trial offered four choices and an option to reject all four. Exact decisions include correct rejections. The false match column counts selections when no mate was present.

| Method | Same object, 10 trials | Simulated edges, 24 trials | False matches, 12 absent | Reordered edges, 24 trials |
|---|---:|---:|---:|---:|
| OpenCV | 10 | 16 | 5 | 16 |
| GPT-6.3 Astra, images | 10 | 10 | 12 | 12 |
| GPT-6.3 Astra with OpenCV measurements | 10 | 12 | 10 | 15 |

The photo trials reuse five photographs of four objects. The reordered run changes the presentation and uses fresh model calls on the same cases. Always rejecting would score 12/24 on the simulations. This small development study cannot estimate accuracy on real fractures or establish a general ranking of models. The model name records the requested configuration. We could not inspect the serving weights.

## What the photographs tell us

- **Catalogue screen.** We compared 1,156 published illustrations with six display photographs at 34 overlapping windows each. The 235,824 comparisons tested repeated views of the same surface. The strongest result had five inliers. Review required at least twelve and two area checks. The screen missed three familiar appearances, so zero flags give little evidence that a tablet is absent.
- **Close-up references.** Seven reference photos at two scales against six displays recovered two of those three appearances. Both successes show Ta 721. The method missed Tn 316. These were familiar controls.
- **[Jo 438 and Xn 590](live/jo/README.md).** Two editions place a sign one row apart. Ruling spacing fits both. A preference for lines 14–15 depends on an unverified assumption about a bright patch.
- **[Un 6 and Xn 1439](live/geometry/README.md).** The best front alignment ranked third on the reverse. [Varying the alignment assumptions](live/geometry/sensitivity.md) exposed differences smaller than the uncertainty in the images.

The study is closed at the current evidence limit. An independently documented fracture surface or a calibrated view distinguishing the proposed placements would justify reopening it.

## Run it

Python 3.12 can recount the published measurements offline with no packages, images or model access.

```sh
python3 -B verify.py
python3 -B live/audit/check.py
```

To inspect all 24 simulated trials, download the repository and open [docs/explorer.html](docs/explorer.html) locally. It contains synthetic profiles only. For the test suite and a new synthetic run on Linux use the following commands.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m loop.run --out output/demo --smoke
python -m loop.run --out output/demo --smoke --replay
```

## Research record

| Directory | Contents |
|---|---|
| [live/pilot](live/pilot/PLAN.md) | Frozen protocol, keys, measurements, saved decisions and permutations |
| [live/audit](live/audit/INDEPENDENT.md) | Separate recount and [repeat analysis](live/audit/REPEAT.md) |
| [live/recovery](live/recovery) | Per-source best windows and catalogue pair batch summaries |
| [loop](loop/PLAN.md) and [adapt](adapt/PLAN.md) | Synthetic experiments, selection rules and resumable event journals |
| [docs](docs/REPRODUCE.md) | Input credits, software versions and replication instructions |

This repository contains code, derived measurements and source references. It excludes third-party photographs, edition PDFs, original model panels and private research logs. Consult [rights and attribution](RIGHTS.md) before reuse.
