# Original MATLAB demo

The author-provided [RGBD-Fusion project page](https://royorel.github.io/rgbd_fusion.html)
links the [original MATLAB archive](https://royorel.github.io/projectpage/rgbd_fusion.zip).
Its exact archive/file hashes are in MANIFEST.json. Original files are not
mirrored in this repository: the release is research-only, prohibits commercial
use and requires the authors' written permission for redistribution.

The archive supplies four readable MATLAB helpers/drivers and six protected
P-code functions, plus two example scenes. The numerical solver is not readable
source. The supplied preparation script also refers to an absent OUR_face data
triple while loading the cheeseburger image; it is not a ready-to-run default.
The historical back-projection helper subtracts its pixel offset twice. The new
implementation documents its own coordinate convention separately.

Keep locally fetched original archives/data unchanged and out of version control.
The updated/ code is new reference work; no decompilation or solver-equivalence
claim is made. Original papers, code and data retain their existing terms.

To download and verify an unchanged local copy for use under those terms:

```sh
python original/fetch.py
```

This writes the archive and its 18 files to the ignored `original/vendor/`
directory. It does not execute MATLAB or modify the original scripts. An
existing destination is accepted only if all archive and file hashes match;
modified files are never overwritten. The verified archive is 2,539,802 bytes.
