# Results on ETH3D courtyard

Real photos (38, one camera) and two real laser scans, thinned to 4.5 M points. December
2026, one realisation of the simulated camera positions (sigma 2 cm). Code and data:
[benchmarks](../../benchmarks/README.md). ETH3D: Schöps et al., CVPR 2017.

| Case | centres, mm | rotation, deg | tie points matched |
|---|---|---|---|
| free network on the camera positions | 9.9 | 0.063 | - |
| camera positions only | 9.8 | 0.063 | - |
| reference cloud only | 7.0 | 0.034 | 95 % |
| reference cloud, point to plane | 7.1 | 0.034 | 95 % |
| cloud, focal length 0.2 % wrong at the start | 7.7 | 0.036 | 95 % |
| cloud, block displaced by 1 m and 2 deg | 7.0 | 0.034 | 95 % |

- **The start does not matter.** Displaced by 1 m, the block is recognised as out of
  reach, aligned with ICP, and ends in the same place.
- **The reference limits the accuracy that can be shown.** After the best similarity, the
  camera centres still differ by 5.4 mm RMS from the ETH3D poses, and by 5.3 mm without any
  cloud: the two networks have a different shape. With the same tie points, the ETH3D poses
  give a median reprojection error of 0.52 px and a median distance to the scan of 5.6 mm;
  the cloud bundle gives 0.46 px and 5.2 mm. It minimises both, so this shows that it is
  consistent with the data, not that it is closer to the truth.
- **`chi2 cam` (about 100) cannot be read as usual.** The predicted sigma of a centre is
  0.7 mm, far below the error of the reference. The covariances with a cloud are optimistic
  (see [ENRICH](enrich.md)), but this dataset cannot say by how much.
