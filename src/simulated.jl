# Semi-synthetic data: a known disk plus a star, simulated with RhapsodieDirect

"""
    string_to_noise_model(noise_model_str, size, star_max_intensity, corr_amplitude, corr_filter_size, verbose)

Noise model from its name: `"correlated"`, `"diagonal_and_correlated"`, anything else gives `DiagonalNoise`.
"""
function string_to_noise_model(noise_model_str::String, size::Int = 128, star_max_intensity::Float64 = 1.0, corr_amplitude::Float64 = 0.0, corr_filter_size::Float64 = 1.5, verbose::Bool = true)
    noise_type = lowercase(strip(noise_model_str))
    if noise_type == "correlated"
        model = RhapsodieDirect.CorrelatedNoise(corr_amplitude, corr_filter_size, size)
        if verbose
            println("CorrelatedNoise selected with amplitude: $corr_amplitude, filter_size: $corr_filter_size, size: $size (star max: $star_max_intensity)")
        end
    elseif noise_type == "diagonal_and_correlated"
        model = RhapsodieDirect.DiagonalAndCorrelatedNoise(corr_amplitude, corr_filter_size, size)
        if verbose
            println("DiagonalAndCorrelatedNoise selected with amplitude: $corr_amplitude, filter_size: $corr_filter_size, size: $size (star max: $star_max_intensity)")
        end
    else
        model = RhapsodieDirect.DiagonalNoise()
        if verbose
            println("DiagonalNoise selected with size: $size")
        end
    end

    return model
end

"""
    init_rhapsodie_leakage(; kwargs...)

Simulate 128×128 data (4 frames, no rotation) from a disk scaled to `alpha` × star maximum, plus the star.

# Keyword Arguments
- `alpha`: disk maximum relative to the star maximum
- `data_folder`, `path_disk`: input files (`"default"` = the package `data/` folder)
- `noise_model_str`, `corr_amplitude`, `corr_filter_size`: noise model, see `string_to_noise_model`
- `is_zero_star`, `is_zero_disk`: simulate without the star or without the disk
- `pcent_dead_pixel`: fraction of dead pixels
- `write_files`, `reg_param_relative`: unused, kept for existing callers

# Returns
- `D`: dataset with the blurred model A, `Dstar`: same data with the unblurred model
- `S_star.I`: star intensity, `AS_noblur`: star on the detector (A's), `nAS`: ||A's||²_W
- `S_disk`: true disk
"""
function init_rhapsodie_leakage(;alpha = 1e-2, write_files=false, data_folder = "default", path_disk::String = "default", noise_model_str::String = "diagonal", corr_amplitude::Float64 = 0.0, corr_filter_size::Float64 = 1.5,
    reg_param_relative::Float64 = 1e-3, verbose::Bool = true, is_zero_star::Bool = false, is_zero_disk::Bool = false, pcent_dead_pixel::Float64 = 0.0)

    (data_folder ==  "default") && (data_folder = replace(pathof(compgrad_Rhapsodie), "src/compgrad_Rhapsodie.jl" => "data"))
    (path_disk == "default") && (path_disk = data_folder*"/sample_for_rhapsodie_128x128.h5")
    path_star = data_folder*"/star_cropped.fits"
    ker = CatmullRomSpline(Float64, Flat)

    if verbose
        println("Paths:")
        println("path_disk: ", path_disk)
        println("path_star: ", path_star)
    end

    # 1. Inputs
    if verbose
        println("Loading data...")
    end
    object_params=ObjectParameters((128,128),(64.,64.))

    dset = h5open(path_disk, "r")
    # permutedims because Julia h5open open in column-major order
    I_disk = permutedims(read(dset["disk_data"])[:,:,1], (2, 1))
    Ip_disk = permutedims(read(dset["disk_data"])[:,:,2], (2, 1))
    θ_disk = permutedims(read(dset["disk_theta"]), (2, 1))
    close(dset)

    STAR_intensity = readfits(path_star)
    coef_disk = alpha*maximum(STAR_intensity)/maximum(I_disk)

    # Convert string to NoiseModel for Python compatibility
    if verbose
        println("-> noise_model_str: ", noise_model_str)
    end
    noise_model = string_to_noise_model(noise_model_str, object_params.size[1], maximum(STAR_intensity), corr_amplitude, corr_filter_size, verbose)

    # Disk and star objects used for the simulation
    S_disk = PolarimetricMap("intensities", coef_disk*(I_disk - Ip_disk), coef_disk*Ip_disk, θ_disk)
    is_zero_disk && (S_disk = PolarimetricMap("intensities", zero(I_disk), zero(I_disk), zero(I_disk)))
    S_star = PolarimetricMap("intensities",  STAR_intensity, zero(STAR_intensity), zero(STAR_intensity))
    is_zero_star && (S_star = PolarimetricMap("intensities", zero(STAR_intensity), zero(STAR_intensity), zero(STAR_intensity)))

    # 2. Direct models
    data_params=DatasetParameters((128,256), 4, 1, 1, (64.,64.))
    indices=get_indices_table(data_params)
    polar_params=set_default_polarisation_coefficients(indices)

    field_params=FieldTransformParameters[]
    for i=1:data_params.frames_total
        push!(field_params, FieldTransformParameters(ker, 0., (0.,0.), (0.,0.), polar_params[i][1], polar_params[i][2]))
    end
    field_transforms = load_field_transforms(object_params, data_params, field_params)

    psf_center = readdlm(data_folder*"/PSF_centers_Airy.txt");
    psf = readfits(data_folder*"/PSF_parametered_Airy.fits");
    blur = set_fft_operator(object_params,(psf[1:end÷2,:]'), psf_center[1:2]; pad_size=0)[1];

    # H: model with blur (A), for the simulation and the gradients
    H = LinearDirectModel(size(S_disk), (128,256,4), S_disk.parameter_type, field_transforms, blur)

    # H_noblur: model without blur, for the star term and nAS
    H_noblur = LinearDirectModel(size(S_disk), (128,256,4), S_disk.parameter_type, field_transforms)

    # 3. Simulated data
    BadPixMap = Float64.(rand(0.0:1e-16:1.0, data_params.size) .> pcent_dead_pixel); #TODO modif
    data, weights = data_simulator_dual_component(BadPixMap, field_transforms, S_disk, S_star; A_disk=blur, noise_model=noise_model);

    # Update weights only for diagonal or diagonal+correlated noise models
    if isa(noise_model, DiagonalNoise) || isa(noise_model, DiagonalAndCorrelatedNoise)
        noise_model = with_weights(noise_model, weights)
    end

    D = Dataset(data, noise_model, H)
    Dstar = Dataset(data, noise_model, H_noblur)

    # 4. Star terms
    AS_noblur = H_noblur * S_star

    # ||A's||²_W, star response not scaled by lambda
    nAS = !isnothing(weights) ? sum(weights .* abs2.(AS_noblur)) : nothing

    return D, Dstar, S_star.I, AS_noblur, nAS, S_disk
end
