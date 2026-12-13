# Un 6 and Xn 1439 • upper association

**The front outline does not select a unique position, and the reverse does not corroborate the front winner.** This exploratory result leaves an intervening gap, lost material and direct contact at another depth unresolved. The proposed upper location and both faces had been seen previously. No independent discovery or blind evaluation is claimed.

[Palace of Nestor IV, printed pp. 8–11](https://lockwoodpressonline.com/index.php/ebooks/catalog/download/94/180/4776?inline=1#page=85) supplies four separate raster images. [LiBER 5374](https://liber.cnr.it/tablet/view/5374) records the association. We used the upper envelope of Un 6 and the lower envelope of Xn 1439. The nominal widths of 110 and 28 mm imply 7.918 and 7.893 px/mm. Each object has one isotropic scale shared across its faces, with co-centred raster boxes. Approximate dimensions, different crops, perspective and tilt make this an assumption. Xn 1439's front height at this scale is 27.9 mm versus the catalogue's approximate 26 mm.

## Fixed-pose transfer

X and Y are the small raster centre measured right and down from the main front raster's upper left. Angles are positive clockwise. Values below are mean absolute **vertical outline separations** in nominal millimetres. Each pose was frozen before reverse scoring.

| Front proposal | X | Y | Angle | Front | Reverse |
|---|---:|---:|---:|---:|---:|
| Lowest front error | 41.00 | 14.591 | −5.5° | 1.036 | 2.257 |
| Next at least 4 mm away | 59.50 | 14.464 | −5.5° | 1.073 | 2.178 |
| Winner shifted right 8 mm | 49.00 | 14.591 | −5.5° | 1.076 | 2.152 |
| Winner lifted 2 mm | 41.00 | 12.591 | −5.5° | 3.021 | 4.257 |

At threshold 210, 60 horizontal grid positions spanning 36.25–59.50 mm lie within 0.10 mm of the front minimum. The long, nearly straight central shelf provides little horizontal discrimination. The winner ranks third on the reverse among eight front selections separated by at least 4 mm. Of 26.875 mm sampled support on each side, 45.6% front and 7.9% reverse fall within ±0.5 mm. Maximum front overlap is 0.249 mm. The reverse minimum gap is 0.258 mm. Lifting the pose clears both measured profiles by at least 1.75 mm. The loss rewards proximity by construction, so its increase under separation cannot reject absent contact.

## Reproduction and sensitivity

Use the project environment from the project root. The fetched PDF remains external. Image hashes are checked by research/scans/faces.py.

```sh
python -B live/geometry/front.py inputs/editions/vol1.pdf
python -B live/geometry/rear.py inputs/editions/vol1.pdf
python -B -m pytest -p no:cacheprovider -q live/geometry/test_geometry.py
```

- Threshold below 210, fill holes and keep the largest component. Exclude edge samples landing on crop boundaries. At 0.125 mm sample pitch, test X from 14 to 96 mm every 0.25 mm and angles from −10° to +10° every 0.5°. Require 20 mm horizontal support. For each of 13,489 poses, set Y to the fifth percentile of clearance before translation. This tolerates a small proportion of projected overlap. No threshold is a validated contact criterion.
- front_lock.json records exact placements, alternatives and method hash. Its SHA-256 is `cdf5a68d7af3b57b92d585278a841a74cfac1074e2650b4c3414266b638b0d90`. rear.py checks both hashes. Both reverse images are flipped horizontally then rotated 90° clockwise per prior within-object orientation checks. No reverse alignment update occurs.
- At thresholds 170 and 240, fixed front/reverse errors are 0.876/2.471 and 0.930/2.148 mm. The winner ranks fifth and third respectively. At 210, alternate Xn reverse orientations (identity, horizontal flip then 270° clockwise) give 3.080 and 3.625 mm. Changing Xn physical size by ±5% gives 1.849–2.826 mm reverse error. Recalibrating rear widths separately gives 1.665 mm. These changes exceed the differences between competing positions. No sensitivity result replaced the locked pose.
