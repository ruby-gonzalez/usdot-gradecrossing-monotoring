# E36 step 1: camera geometry from the scene (no site measurements) — status 2026-10-19

`vanishing.py` finds three vanishing points per camera setup; `bev_check.py <setup> 0 out.jpg` warps the empty crossing
to a top-down (bird's-eye) view with the result, as a visual check.

| Setup | Rails | Vertical (poles, building edges) | Focal length (rails + vertical) | Top-down check |
|---|---|---|---|---|
| 10th day | (1054, 84), 69 segments | (1058, 4872), 91 segments | 1035 px | rails parallel, crossing panels rectangular, crosswalk stripes evenly spaced |
| 10th night | (1043, 89): same camera as day | lines almost parallel: no estimate | — (use 10th day) | — |
| bicentennial day | (-539, 109), 140 segments | lines almost parallel: no estimate | — | — |
| bicentennial night | (-300, 166): camera moved since day | (572, 10836), 37 segments | 1403 px | not checked yet |

- **Rails** are found reliably at every setup (the rail lines converge cleanly).
- **Road traffic is not a usable second direction:** at the 10th the cars move almost horizontally across the image (the
  vanishing point is at infinity), at bicentennial there are two traffic flows. Kept in `vanishing.json` for reference only.
- **Scale from the rail gauge (10th day):** the two rails of the track lie 0.49 camera-heights apart. With the standard
  gauge (1.435 m between the rails' inner edges, about 1.5 m between their centres) the camera is about 3 m above the road.
- **Camera roll is not zero** (horizon tilted 5.3 degrees at the 10th day), so "rails + level horizon" is not a safe
  shortcut for setups without good vertical lines.

Next:
1. A robust vertical direction: vertical edges of many vehicles and poles over many frames, not one empty picture.
2. Map wheel contact points (E35) into the top-down view: distance to the nearest rail in metres; the vehicle's direction
   from two wheels on the same side.
3. 3D boxes: a car-sized box (length / width priors) placed on that wheel line gives the full footprint.

## Update 2026-10-20: calibration from rails + panel joints (calibrate.py)

The vertical from poles and building edges is replaced by a second road direction: the joints between the concrete
crossing panels, at right angles to the rails. With the rails they give the horizon and the focal length directly.

| Setup | Focal length per recording (px) | Used | Camera height, rail gauge | Camera height, car sizes |
|---|---|---|---|---|
| 10th day | 1039-1099 | 1068 | 2.71 m | 3.0 m |
| 10th night | 1042-1065 | 1049 | 2.59 m | 3.2 m |
| bicentennial day | 1159-1219 | 1183 | 2.19 m | 1.6 m |
| bicentennial night | 1055-1071 | 1067 | 2.04 m | 0.8 m (edge of the search: not plausible) |

The pole-based estimate agrees at the 10th (1035 px). The 3D boxes built on this are in `fix5_results.md`.
