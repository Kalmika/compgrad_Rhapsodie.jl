# compgrad_Rhapsodie.jl

Data term of [RhapsodieDirect](https://github.com/LaurenceDenneulin/RhapsodieDirect) (chi2 and its gradient)
for polarimetric imaging of circumstellar disks, called from Python (astroFlow) through juliacall.

The disk is `x = (Iu, Ip, θ)` with a fixed angle θ. The gradients are taken with respect to `(Iu, Ip)`,
with a star term added to the model: `r = A x + α A's - y`.

## Install

```julia
using Pkg
pkg"registry add General"
pkg"registry add https://github.com/emmt/EmmtRegistry"
Pkg.add(url="https://github.com/Kalmika/RhapsodieDirect.git")
Pkg.add(url="https://github.com/Kalmika/compgrad_Rhapsodie.jl.git")
```

## Contents

| File | Role |
|---|---|
| `src/simulated.jl` | `init_rhapsodie_leakage`: semi-synthetic data from the disk and star of `data/` |
| `src/sphere.jl` | `init_sphere_leakage`, `sphere_disk_theta`: real SPHERE/IRDIS data (`Parameters.txt`, FITS, PSF, crosstalk) |
| `src/gradients.jl` | `comp_grad` (any noise model), `comp_grad_fast!` (diagonal + correlated noise, no allocation), `comp_grad_speckle_scalar_leakage`, `apply_direct_model*` |
| `src/legacy.jl` | `comp_grad_disk_scalar_leakage`: given star, scalar amplitude (astroDiffusion) |

## Example (Python)

```python
from juliacall import Main as jl
import numpy as np
jl.seval("using RhapsodieDirect, compgrad_Rhapsodie")
D, Dstar, star, As, nAS, S_disk = jl.init_rhapsodie_leakage(noise_model_str="diagonal", verbose=False)
x = np.random.rand(3, 128, 128)          # (Iu, Ip, θ)
g, chi2, info = jl.comp_grad(x, D, Dstar, As)
g = np.array(g)                           # gradient of chi2 / 2 in (Iu, Ip), zero on θ
```

## Tests

```julia
] test compgrad_Rhapsodie
```
