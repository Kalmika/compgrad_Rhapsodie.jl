# Checks of the gradients on the simulated data of init_rhapsodie_leakage
using Test, Random, LinearAlgebra
using RhapsodieDirect, compgrad_Rhapsodie

# Random disk (3, H, W) = (Iu, Ip, θ)
function random_disk(n)
    x = abs.(randn(3, n, n))
    x[3, :, :] .= randn(n, n)
    return x
end

@testset "compgrad_Rhapsodie" begin
    Random.seed!(1)
    D, Dstar, _, As, _, _ = init_rhapsodie_leakage(noise_model_str = "diagonal", verbose = false, pcent_dead_pixel = 0.01)
    x = random_disk(128)
    leak = 0.5 .* As

    @testset "gradient = finite differences" begin
        # chi2 is quadratic in (Iu, Ip): central difference is exact, d chi2 = 2 <g, d>
        g, _, _ = comp_grad(x, D, Dstar, leak)
        d = randn(size(x)); d[3, :, :] .= 0
        h = 1e-3
        chi2(z) = comp_grad(z, D, Dstar, leak)[2]
        fd = (chi2(x .+ h .* d) - chi2(x .- h .* d)) / (2h)
        @test fd ≈ 2 * dot(g, d) rtol = 1e-6
    end

    @testset "legacy and speckle gradients = comp_grad" begin
        # Same residual and weights with diagonal noise
        g, c, _ = comp_grad(x, D, D, leak)
        xj = permutedims(x, (2, 3, 1))
        g1, c1 = comp_grad_disk_scalar_leakage(xj, 0.5, As, D)
        @test permutedims(g1, (3, 1, 2)) ≈ g rtol = 1e-12
        @test c1 ≈ c rtol = 1e-12
        # Speckle gradient takes B' from its second dataset: give it A as well
        g0, c0, _ = comp_grad(x, D, D, zero(As))
        g2, c2 = comp_grad_speckle_scalar_leakage(xj, D, D)
        @test permutedims(g2, (3, 1, 2)) ≈ g0 rtol = 1e-12
        @test c2 ≈ c0 rtol = 1e-12
    end

    @testset "comp_grad_fast! = comp_grad" begin
        Random.seed!(2)
        D, Dstar, _, As, _, _ = init_rhapsodie_leakage(noise_model_str = "diagonal_and_correlated", corr_amplitude = 5000.0,
                                                       verbose = false, pcent_dead_pixel = 0.01)
        leak = 0.5 .* As
        g, c, info = comp_grad(x, D, Dstar, leak; additive_variance = 0.1, rtol = 1e-10, maxiter = 500)
        ws = setup_precision_workspace(Dstar, size(D.data))
        ga = zeros(size(x))
        cf, infof = comp_grad_fast!(ga, x, D, Dstar, leak, ws; additive_variance = 0.1, rtol = 1e-10, maxiter = 500)
        @test info.converged && infof.converged
        @test ga ≈ g rtol = 1e-6
        @test cf ≈ c rtol = 1e-8
    end

    # Object window on real SPHERE data, skipped without the PDS70 folder
    pds70 = "/scratch/qvillegas/astro_data/PDS70"
    isdir(pds70) && @testset "object_size window = zero-padded full model" begin
        kw = (downsample = 2, noise_model_str = "diagonal", verbose = false)
        N, n = 150, 128
        D, Dstar, star = init_sphere_leakage(pds70; kw...)
        Dw, Dstarw, star_w = init_sphere_leakage(pds70; object_size = n, kw...)
        @test object_window(D.direct_model) === nothing
        o, full = object_window(Dw.direct_model)
        @test o == (12, 12) && full == (N, N)
        r_, c_ = o[1]+1:o[1]+n, o[2]+1:o[2]+n
        @test star_w == star[r_, c_]
        θ = sphere_disk_theta(pds70; downsample = 2, object_size = n)
        @test θ ≈ sphere_disk_theta(pds70; downsample = 2)[r_, c_] atol = 1e-12
        @test_throws ErrorException init_sphere_leakage(pds70; object_size = N + 1, kw...)
        x = random_disk(n); x[3, :, :] .= θ
        xpad = zeros(3, N, N); xpad[:, r_, c_] .= x
        r = randn(size(D.data))
        for (Hw, Hf) in ((Dw.direct_model, D.direct_model), (Dstarw.direct_model, Dstar.direct_model))
            # direct = full model on the zero-padded object, adjoint = window of the full adjoint
            @test apply_direct_model(x, Hw) == apply_direct_model(xpad, Hf)
            gw, gf = Hw' * r, Hf' * r
            @test gw.I == gf.I[r_, c_] && gw.Q == gf.Q[r_, c_] && gw.U == gf.U[r_, c_]
            # dot test on the Stokes maps
            S = PolarimetricMap("intensities", x[1, :, :] - x[2, :, :], x[2, :, :], x[3, :, :])
            @test dot(Hw * S, r) ≈ dot(S.I, gw.I) + dot(S.Q, gw.Q) + dot(S.U, gw.U) rtol = 1e-10
        end
    end
end
