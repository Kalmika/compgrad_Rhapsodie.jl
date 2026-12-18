# Data term of RhapsodieDirect (chi2 and gradient) for astroFlow, called from Python via juliacall
module compgrad_Rhapsodie

using RhapsodieDirect
using DelimitedFiles
using AstroFITS
using InterpolationKernels
using HDF5
using LinearAlgebra
using RhapsodieDirect: LazyAlgebra
import RhapsodieDirect: apply!, vcreate

export
    # simulated data
    init_rhapsodie_leakage, string_to_noise_model,
    # SPHERE data
    init_sphere_leakage, sphere_disk_theta,
    CroppedDirectModel, object_window,
    SphereMetadata, read_sphere_parameters,
    read_matrix_file, expand_ndit, read_crosstalk_coefficients,
    # gradients
    comp_grad, comp_grad_fast!, setup_precision_workspace,
    comp_grad_speckle_scalar_leakage,
    apply_direct_model, apply_direct_model_transpose, apply_direct_model_inverse,
    # old astroDiffusion setup
    comp_grad_disk_scalar_leakage

include("simulated.jl")
include("cropped.jl")
include("sphere.jl")
include("gradients.jl")
include("legacy.jl")

end # module compgrad_Rhapsodie
