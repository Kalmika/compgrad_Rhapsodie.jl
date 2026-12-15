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
end
