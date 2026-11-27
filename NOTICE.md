# Attribution and release boundaries

RGBD-Fusion: Real-Time High Precision Depth Recovery was published at CVPR
2015 by Roy Or-El, Guy Rosman, Aaron Wetzler, Ron Kimmel and Alfred M.
Bruckstein. See the [paper and original project page](https://royorel.github.io/rgbd_fusion.html).

The 2026 `updated/` Python implementation is new, independently written
reference work based on the published problem and method concepts. It does
not contain or decompile the protected MATLAB solver. Its solver, optimization
choices and tests differ from the paper implementation. The MIT license in
`updated/LICENSE` covers the newly authored Python implementation, tests,
synthetic examples and their documentation.
The newly authored `original/fetch.py` verification tool is also covered by
that MIT license; the downloaded release is not.

The original MATLAB archive, sample data, paper, figures and upstream site
retain their respective existing terms. In particular, the MATLAB release
states research-only use, prohibits commercial use and requires written
permission for redistribution. They are not covered by the new MIT license
and are not mirrored here. `original/MANIFEST.json` records the upstream URL
and hashes so a locally obtained copy can be checked without modifying it.

No paper accuracy, benchmark, real-time performance or equivalence to the
original protected solver is established by this repository's new tests.
