# Old astroDiffusion setup: the star is given, only its scalar amplitude is estimated

"""
    comp_grad_disk_scalar_leakage(x, alpha_s, leakage, D; gamma=0)

Chi2 and gradient A' W r with r = A x + alpha_s * leakage - y (diagonal noise).

# Arguments
- `x`: disk (Iu, Ip, θ), shape (H, W, 3)
- `alpha_s`: star amplitude
- `leakage`: star term on the detector
- `D`: data, weights and model A

# Keyword Arguments
- `gamma`: additive standard deviation, r is divided by 1 + gamma² w

# Returns
- `grad_x`, `chi2`
"""
function comp_grad_disk_scalar_leakage(x::AbstractArray{T,3}, alpha_s::T, leakage::AbstractArray{T,3}, D; gamma::T = zero(T)) where {T<:AbstractFloat}
    S_disk = PolarimetricMap("intensities", x[:, :, 1] - x[:, :, 2], x[:, :, 2], x[:, :, 3])
    g = copy(S_disk)

    # residual = A x + alpha_s * leakage - y
    Ax = D.direct_model * S_disk
    residual = Ax .+ alpha_s*leakage .- D.data

    # Additive variance gamma²: precision w / (1 + gamma² w) in the gradient
    if gamma != zero(T)
        residual = residual ./ (1 .+ gamma^2 .* D.noise_model.weights)
    end

    weighted_residual = D.noise_model.weights .* residual

    chi2 = dot(residual, weighted_residual)

    # A^T * weighted_residual
    apply!(g, D.direct_model', weighted_residual)

    grad_x = transform_polarimetric_to_array(g, S_disk, x)

    return grad_x, chi2
end
