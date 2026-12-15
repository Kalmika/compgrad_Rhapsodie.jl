# Data term: chi2 and gradient in (Iu, Ip) for a fixed θ; x is (3, H, W) from Python or (H, W, 3)

# x (3, H, W) = (Iu, Ip, θ) -> A x
function apply_direct_model(input_array::AbstractArray{T,3}, julia_direct_model::LinearDirectModel{T}) where {T<:AbstractFloat}
    S = PolarimetricMap("intensities", input_array[1, :, :] - input_array[2, :, :], input_array[2, :, :], input_array[3, :, :])
    return julia_direct_model * S
end

function apply_direct_model_transpose(input_measurement_vector::AbstractArray{T,3}, julia_direct_model::DirectModel) where {T<:AbstractFloat}
    return julia_direct_model' * input_measurement_vector
end

function apply_direct_model_inverse(input_measurement_vector::AbstractArray{T,3}, julia_direct_model::DirectModel) where {T<:AbstractFloat}
    return julia_direct_model \ input_measurement_vector
end

"""
    transform_polarimetric_to_array(g, S, x)

Gradient in Stokes parameters `g` -> gradient in (Iu, Ip), zero on θ, in the layout of `x`.
"""
function transform_polarimetric_to_array(g::PolarimetricMap{T}, S::PolarimetricMap{T}, x::AbstractArray{T,3}) where {T<:AbstractFloat}
    # Chain rule: Q = Ip cos 2θ, U = Ip sin 2θ
    grad_Iu = g.I
    grad_Ip = cos.(2*S.θ) .* g.Q + sin.(2*S.θ) .* g.U
    grad_theta = zeros(T, size(g.I))

    if size(x, 3) == 3
        # Format Julia: (H, W, 3) - channels last
        ga = similar(x)
        ga[:, :, 1] = grad_Iu
        ga[:, :, 2] = grad_Ip
        ga[:, :, 3] = grad_theta
    elseif size(x, 1) == 3
        # Format Python: (3, H, W) - channels first
        ga = similar(x)
        ga[1, :, :] = grad_Iu
        ga[2, :, :] = grad_Ip
        ga[3, :, :] = grad_theta
    else
        error("x must be (H, W, 3) or (3, H, W), got: $(size(x))")
    end

    return ga
end

"""
    transform_polarimetric_to_array!(ga, g, S, x)

In-place `transform_polarimetric_to_array`.
"""
function transform_polarimetric_to_array!(ga::AbstractArray{T,3}, g::PolarimetricMap{T}, S::PolarimetricMap{T}, x::AbstractArray{T,3}) where {T<:AbstractFloat}
    # Chain rule: Q = Ip cos 2θ, U = Ip sin 2θ
    grad_Iu = g.I
    grad_Ip = cos.(2*S.θ) .* g.Q + sin.(2*S.θ) .* g.U

    if size(x, 3) == 3
        # Format Julia: (H, W, 3) - channels last
        ga[:, :, 1] .= grad_Iu
        ga[:, :, 2] .= grad_Ip
        ga[:, :, 3] .= zero(T)
    elseif size(x, 1) == 3
        # Format Python: (3, H, W) - channels first
        ga[1, :, :] .= grad_Iu
        ga[2, :, :] .= grad_Ip
        ga[3, :, :] .= zero(T)
    else
        error("x must be (H, W, 3) or (3, H, W), got: $(size(x))")
    end

    return ga
end

"""
    comp_grad(x, dataset_disk, dataset_speckle, dm_on_speckle_mean; kwargs...)

Chi2 and gradient of r'(C + λI)⁻¹r with r = A x + dm_on_speckle_mean - y, for any noise model.

# Arguments
- `x`: disk (Iu, Ip, θ), shape (3, H, W)
- `dataset_disk`: data and model A
- `dataset_speckle`: noise model used for the precision
- `dm_on_speckle_mean`: star term, e.g. `alpha_star * leakage_term`

# Keyword Arguments
- `additive_variance`: λ (default `nothing`)
- `rtol`, `maxiter`, `verbose`: PCG settings (correlated noise only)

# Returns
- `ga`: gradient, same shape as `x`, `chi2`, `info`: PCG convergence info
"""
function comp_grad(x::AbstractArray{T,3}, dataset_disk::Dataset{T}, dataset_speckle::Dataset{T}, dm_on_speckle_mean::AbstractArray{T,3};
    additive_variance::Union{Nothing, T} = nothing,
    rtol::Real = 1e-5,
    maxiter::Int = 200,
    verbose::Bool = false) where {T<:AbstractFloat}

    # x is (3, H, W): Iu, Ip, θ
    S = PolarimetricMap("intensities", x[1, :, :] - x[2, :, :], x[2, :, :], x[3, :, :])
    g = copy(S)

    # residual = Ax + a*Bs - y (dm_on_speckle_mean = alpha_star * leakage_term)
    residual = dataset_disk.direct_model * S + dm_on_speckle_mean - dataset_disk.data

    # (C + λI)^{-1} * residual
    weighted_residual, info = RhapsodieDirect.apply_precision(
        residual,
        dataset_speckle,
        rtol=rtol,
        additive_variance=additive_variance,
        maxiter=maxiter,
        verbose=verbose
    )

    # A^T * weighted_residual
    apply!(g, dataset_disk.direct_model', weighted_residual)

    # chi2 = residual^T * W * residual
    chi2 = dot(residual, weighted_residual)

    ga = transform_polarimetric_to_array(g, S, x)

    return ga, chi2, info
end

"""
    setup_precision_workspace(dataset_speckle, data_shape; additive_variance=0)

Buffers of `comp_grad_fast!`, created once before the optimization loop.

# Arguments
- `dataset_speckle`: dataset with a `DiagonalAndCorrelatedNoise`
- `data_shape`: shape of the data, e.g. `size(dataset_disk.data)`

# Returns
- `PrecisionWorkspace` for `apply_precision_fast!`
"""
function setup_precision_workspace(dataset_speckle::Dataset{T}, data_shape; additive_variance::T=zero(T)) where {T}
    return RhapsodieDirect.create_precision_workspace(dataset_speckle.noise_model, data_shape, additive_variance)
end

"""
    comp_grad_fast!(ga, x, dataset_disk, dataset_speckle, dm_on_speckle_mean, workspace; kwargs...)

`comp_grad` without allocations in the PCG, for `DiagonalAndCorrelatedNoise` only; the gradient is written in `ga`.

# Arguments
- `ga`: output gradient, same shape as `x`
- `x`, `dataset_disk`, `dataset_speckle`, `dm_on_speckle_mean`: as in `comp_grad`
- `workspace`: from `setup_precision_workspace`

# Keyword Arguments
- `additive_variance`, `rtol`, `maxiter`, `verbose`: as in `comp_grad`
- `error_on_non_convergence`: throw if the PCG does not converge

# Returns
- `chi2`, `info`: PCG convergence info
"""
function comp_grad_fast!(
    ga::AbstractArray{T,3},
    x::AbstractArray{T,3},
    dataset_disk::Dataset{T},
    dataset_speckle::Dataset{T},
    dm_on_speckle_mean::AbstractArray{T,3},
    workspace;
    additive_variance::Union{Nothing, T} = nothing,
    rtol::Real = 1e-5,
    maxiter::Int = 200,
    verbose::Bool = false,
    error_on_non_convergence::Bool = false
) where {T<:AbstractFloat}

    # x is (3, H, W): Iu, Ip, θ
    S = PolarimetricMap("intensities", x[1, :, :] - x[2, :, :], x[2, :, :], x[3, :, :])
    g = copy(S)

    # residual = Ax + a*Bs - y (dm_on_speckle_mean = alpha_star * leakage_term)
    residual = dataset_disk.direct_model * S + dm_on_speckle_mean - dataset_disk.data

    # (C + λI)^{-1} * residual, stored in workspace.weighted_residual
    info = RhapsodieDirect.apply_precision_fast!(
        dataset_speckle.noise_model,
        residual,
        dataset_speckle.direct_model,
        workspace;
        additive_variance=additive_variance,
        rtol=rtol,
        maxiter=maxiter,
        verbose=verbose,
        error_on_non_convergence=error_on_non_convergence
    )

    weighted_residual = workspace.weighted_residual

    # A^T * weighted_residual
    apply!(g, dataset_disk.direct_model', weighted_residual)

    # chi2 = residual^T * W * residual
    chi2 = dot(residual, weighted_residual)

    transform_polarimetric_to_array!(ga, g, S, x)

    return chi2, info
end

"""
    comp_grad_speckle_scalar_leakage(x, D, D2)

Chi2 of r = A x - y and gradient B' W r, with A from `D` and B from `D2` (diagonal noise).

# Arguments
- `x`: disk (Iu, Ip, θ), shape (H, W, 3)
- `D`: data, weights and model A; `D2`: model B

# Returns
- `grad_x`, `chi2`
"""
function comp_grad_speckle_scalar_leakage(x::AbstractArray{T,3}, D, D2) where {T<:AbstractFloat}
    S_disk = PolarimetricMap("intensities", x[:, :, 1] - x[:, :, 2], x[:, :, 2], x[:, :, 3])
    g = copy(S_disk)

    # residual = A x - y
    Ax = D.direct_model * S_disk
    residual = Ax .- D.data

    weighted_residual = D.noise_model.weights .* residual

    chi2 = dot(residual, weighted_residual)

    # B^T * weighted_residual
    apply!(g, D2.direct_model', weighted_residual)

    grad_x = transform_polarimetric_to_array(g, S_disk, x)

    return grad_x, chi2
end
