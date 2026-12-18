# Real SPHERE/IRDIS data: file reading, binning and dataset construction

# Parameters.txt layout (HD109562, AB Aurigae, RY Lup):
#   line 1                 dim_y
#   line 2                 n_frames (NTOT)
#   line 3                 ndit (frames per HWP position)
#   line 4                 n_angles
#   lines 5-6              star centre, written (x, y) = (column, row)
#   lines 7 .. 6+n_angles  field rotation angles in degrees, one per frame
#   lines 7+n, 8+n         right-channel offset, written (x, y) = (column, row)
# The last two values are the offset of the right IRDIS channel (as read by Rhapsodie.jl and PADI).
# SphereMetadata is in Julia order (row, column) with angles in radians: centre and offset are
# swapped, the offset is negated (checked by cross-correlating the two channels on HD109562 and AB Aur).
# The angle sign is not applied here, see `angle_sign` in init_sphere_leakage.
struct SphereMetadata
    dim_y::Int
    n_frames::Int
    ndit::Int
    n_angles::Int
    center::NTuple{2,Float64}         # (row, column), Julia array order
    rot_angles::Vector{Float64}       # radians, one per frame, unsigned
    epsilon_right::NTuple{2,Float64}  # (row, column) offset of the right channel
end

# Reader function with your default path
function read_sphere_parameters(filepath::String="/scratch/qvillegas/astro_data/Ab Aurigae/Parameters.txt")
    println("Reading: ", filepath)

    # Drop blank lines, including trailing ones, before indexing by line number.
    lines = filter(!isempty, strip.(readlines(filepath)))
    if length(lines) < 9
        error("Parameters file seems too short: ", filepath)
    end

    dim_y    = Int(parse(Float64, lines[1]))
    n_frames = Int(parse(Float64, lines[2]))
    ndit     = Int(parse(Float64, lines[3]))
    n_angles = Int(parse(Float64, lines[4]))

    expected = 6 + n_angles + 2
    if length(lines) != expected
        error("Parameters file has $(length(lines)) non-empty lines, expected " *
              "$expected (= 6 + n_angles + 2) with n_angles=$n_angles: $filepath")
    end
    if n_angles != n_frames
        @warn "n_angles ($n_angles) differs from n_frames ($n_frames): this file does not provide one field angle per frame" filepath
    end

    # File stores (x, y) = (column, row); swap into Julia array order.
    center = (parse(Float64, lines[6]), parse(Float64, lines[5]))

    rot_angles = [deg2rad(parse(Float64, lines[6 + i])) for i in 1:n_angles]

    # Swap into (row, column) and negate: see the comment block above.
    epsilon_right = (-parse(Float64, lines[end]), -parse(Float64, lines[end-1]))

    return SphereMetadata(dim_y, n_frames, ndit, n_angles, center, rot_angles, epsilon_right)
end

"""
    read_matrix_file(filepath)

Read a text file of space/tab-separated values.

# Returns
- `matrix::Matrix{Float64}` of shape (n_rows, n_cols), `n_rows`, `n_cols`
"""
function read_matrix_file(filepath::String)
    lines = readlines(filepath)
    non_empty_lines = [line for line in lines if !isempty(strip(line))]
    n_rows = length(non_empty_lines)
    if n_rows == 0
        error("Empty matrix file: ", filepath)
    end

    first_row_values = split(strip(non_empty_lines[1]))
    n_cols = length(first_row_values)
    matrix = zeros(Float64, n_rows, n_cols)

    for i in 1:n_rows
        values = split(strip(non_empty_lines[i]))
        if length(values) != n_cols
            @warn "Row $i has $(length(values)) values, expected $n_cols. Truncating/ignoring extras."
        end
        for j in 1:min(length(values), n_cols)
            matrix[i, j] = parse(Float64, values[j])
        end
    end

    return matrix, n_rows, n_cols
end

# Duplicate each row ndit times
function expand_ndit(data::Matrix{Float64}, ndit::Int)
    n_rows = size(data, 1)
    n_cols = size(data, 2)
    expanded = zeros(Float64, n_rows * ndit, n_cols)
    for i in 1:n_rows
        for rep in 1:ndit
            expanded[(i-1)*ndit + rep, :] = data[i, :]
        end
    end
    return expanded
end

# Polarimetric coefficients with crosstalk, one row per HWP position expanded to one row per frame
function read_crosstalk_coefficients(filepath::String="/scratch/qvillegas/astro_data/Ab Aurigae/instruments_values_with_crosstalk.txt"; ndit::Int=4)
    println("Reading coefficients from: ", filepath)
    raw_coeffs, n_hwp, n_cols = read_matrix_file(filepath)
    println("Detected: $n_hwp rows × $n_cols columns")
    expanded_coeffs = expand_ndit(raw_coeffs, ndit)
    println("Expanded to: $(size(expanded_coeffs, 1)) rows × $(size(expanded_coeffs, 2)) columns")
    return expanded_coeffs, n_hwp, n_cols
end

# b×b binning of the first two dimensions of a cube (h, w, n_frames).
#   reduce = :sum        -> block sum (detector data, flux kept)
#   reduce = :mean       -> block mean
#   reduce = :precision  -> precision weights 1/Σ(1/w), 0 if any w <= 0
function bin_slices(A::AbstractArray{T,3}, b::Int; reduce::Symbol = :sum) where {T}
    b == 1 && return A
    h, w, n = size(A)
    @assert h % b == 0 && w % b == 0 "size ($h,$w) not divisible by bin factor $b"
    H, W = h ÷ b, w ÷ b
    out = zeros(T, H, W, n)
    for k in 1:n, j in 1:W, i in 1:H
        block = @view A[(i-1)*b+1:i*b, (j-1)*b+1:j*b, k]
        if reduce === :sum
            out[i, j, k] = sum(block)
        elseif reduce === :mean
            out[i, j, k] = sum(block) / (b * b)
        elseif reduce === :precision
            s = zero(T)
            ok = true
            for v in block
                v <= 0 ? (ok = false; break) : (s += one(T) / v)
            end
            out[i, j, k] = ok ? one(T) / s : zero(T)
        else
            error("unknown reduce=$reduce")
        end
    end
    return out
end

# b×b binning of a 2D map (PSF); remainder cropped at axis end, kept indices unchanged.
function bin_map(A::AbstractMatrix{T}, b::Int; reduce::Symbol = :sum) where {T}
    b == 1 && return A
    h, w = size(A)
    hb, wb = h - h % b, w - w % b
    return bin_slices(reshape(collect(A[1:hb, 1:wb]), hb, wb, 1), b; reduce = reduce)[:, :, 1]
end

# Native -> binned 1-based position (binned pixel j centred at b*j-(b-1)/2).
# Positions only; shifts (dithering, epsilon) are just divided by b.
bin_coord(c::Real, b::Int) = (c + (b - 1) / 2) / b

# Disk polarization angle map, object grid of init_sphere_leakage, star-centred.
# theta_sign = -1: mirrored chirality in SPHERE coeff files (HD109562, AB Aur, RY Lup).
# theta_offset in rad (AB Aur: deg2rad(-48)).
function sphere_disk_theta(data_folder::String; downsample::Int = 1,
                           object_size::Union{Int,Nothing} = nothing,
                           theta_sign::Int = -1, theta_offset::Float64 = 0.0)
    meta = read_sphere_parameters(data_folder * "/Parameters.txt")
    @assert meta.dim_y % downsample == 0 "dim_y=$(meta.dim_y) not divisible by downsample=$downsample"
    center = (bin_coord(meta.center[1], downsample), bin_coord(meta.center[2], downsample))
    N = meta.dim_y ÷ downsample
    n = something(object_size, N)
    o = n == N ? (0, 0) : window_offset(N, n, center)  # same window as init_sphere_leakage
    return sphere_disk_theta(n, center .- o;
                             theta_sign = theta_sign, theta_offset = theta_offset)
end

# Same, explicit (n, n) grid and 1-based (row, col) centre.
function sphere_disk_theta(n::Int, center::NTuple{2,Float64};
                           theta_sign::Int = -1, theta_offset::Float64 = 0.0)
    @assert abs(theta_sign) == 1 "theta_sign must be +1 or -1"
    θ = zeros(Float64, n, n)
    for j in 1:n, i in 1:n
        φ = atan(j - center[2], i - center[1])
        θ0 = 0.5 * atan(-sin(2φ), -cos(2φ))  # = Python make_theta (DDiT)
        θ[i, j] = theta_sign * θ0 + theta_offset
    end
    return θ
end

# PSF file suffix; "parametered" falls back to the only PSF_parametered_*.fits of the folder
function sphere_psf_suffix(data_folder::String, psf_type::String)
    psf_type == "parametered" || return "_$(psf_type)"
    isfile(data_folder * "/PSF_parametered.fits") && return ""
    found = filter(f -> startswith(f, "PSF_parametered_") && endswith(f, ".fits"), readdir(data_folder))
    length(found) == 1 || error("psf_type=\"parametered\": no PSF_parametered.fits and $(length(found)) " *
                                "PSF_parametered_*.fits in $data_folder $found, set psf_type")
    return "_" * chopsuffix(chopprefix(found[1], "PSF_parametered_"), ".fits")
end

"""
    init_sphere_leakage(data_folder; kwargs...)

Datasets of a real SPHERE/IRDIS observation, read from the files of `data_folder`.

# Keyword Arguments
- `psf_type`, `psf_star_type`: PSF files used for the blur and for the star; `psf_type="parametered"`
  reads PSF_parametered.fits, else the only PSF_parametered_*.fits of the folder
- `noise_model_str`, `corr_amplitude`, `corr_filter_size`: noise model, see `string_to_noise_model`
- `downsample`: b×b binning of data, weights, PSF and geometry
- `object_size`: n×n object window on the binned grid, star closest to n/2 (nothing: full grid);
  the object is zero outside the window, the data are unchanged
- `angle_sign`: sign of the field rotation (file angles are unsigned); with the right sign the
  derotated disk stays fixed from frame to frame, with the wrong one it turns twice as fast
- `true_north_deg`: SPHERE true north correction added to every signed angle (0 to disable)
- `apply_epsilon`: shift the right channel by the file offset
- `dither_both_channels`: apply the dithering to the right channel too (zero dithering on HD109562 and AB Aur)
- `data_file`, `weight_file`: FITS files of the data and of the weights
- `drop_empty_frames`: drop the frames whose native weights are all zero (false keeps every frame)
- `leakage`: star term, `"temporal_mean"` (mean of the data over frames) or `"psf"` (star PSF through A')

# Returns
- `D`: dataset with the blurred model, `Dstar`: same data with the unblurred model
- `S_star.I`: star image (zero without star PSF file), `AS_noblur`: star term on the detector, `nAS`: ||AS||²_W
"""
function init_sphere_leakage(data_folder::String;
    psf_type::String = "parametered",
    psf_star_type::String = "estimated",
    noise_model_str::String = "diagonal",
    corr_amplitude::Float64 = 0.0,
    corr_filter_size::Float64 = 1.5,
    downsample::Int = 1,
    angle_sign::Int = -1,
    true_north_deg::Float64 = -1.75,
    apply_epsilon::Bool = true,
    dither_both_channels::Bool = true,
    data_file::String = "DATA_processed_coro.fits",
    weight_file::String = "WEIGHT_processed_coro.fits",
    leakage::String = "temporal_mean",
    drop_empty_frames::Bool = true,
    object_size::Union{Int,Nothing} = nothing,
    verbose::Bool = true
)
    @assert leakage in ("temporal_mean", "psf") "leakage must be \"temporal_mean\" or \"psf\""
    @assert downsample >= 1 "downsample must be >= 1"
    @assert abs(angle_sign) == 1 "angle_sign must be +1 or -1"
    # 1. SPHERE metadata
    verbose && println("Reading SPHERE metadata from: ", data_folder * "/Parameters.txt")
    meta = read_sphere_parameters(data_folder * "/Parameters.txt")
    verbose && println("  dim_y=$(meta.dim_y), n_frames=$(meta.n_frames), ndit=$(meta.ndit), n_angles=$(meta.n_angles)")
    verbose && println("  center=$(meta.center)")

    # Optional binning of object and data together (object = half the data width)
    @assert meta.dim_y % downsample == 0 "dim_y=$(meta.dim_y) not divisible by downsample=$downsample"
    dim_y     = meta.dim_y ÷ downsample
    center    = (bin_coord(meta.center[1], downsample), bin_coord(meta.center[2], downsample))
    eps_right = apply_epsilon ?
        (meta.epsilon_right[1] / downsample, meta.epsilon_right[2] / downsample) : (0., 0.)
    if downsample != 1
        verbose && println("  downsample=$downsample -> dim_y=$dim_y, center=$center")
    end

    n_obj       = something(object_size, dim_y)
    obj_offset  = n_obj == dim_y ? nothing : window_offset(dim_y, n_obj, center)
    object_size = (dim_y, dim_y)
    data_size   = (dim_y, 2 * dim_y)
    n_frames    = meta.n_frames
    ndit        = meta.ndit

    # 2. Object and data parameters
    # hwp_cycles = frames / (4 HWP positions × ndit), as Nangle = NTOT÷(Nframe*4) in PADI
    @assert n_frames % (4 * ndit) == 0 "n_frames=$n_frames not divisible by 4*ndit=$(4*ndit)"
    hwp_cycles = n_frames ÷ (4 * ndit)
    object_params = ObjectParameters(object_size, center)

    # 3. Data and weights
    verbose && println("Loading data and weights from FITS...")
    data    = permutedims(readfits(data_folder * "/" * data_file),   (2, 1, 3))
    weights = permutedims(readfits(data_folder * "/" * weight_file), (2, 1, 3))
    # Frames with all-zero native weights are dropped; kept frames keep their original index
    kept = drop_empty_frames ? [i for i in 1:n_frames if any(!iszero, view(weights, :, :, i))] : collect(1:n_frames)
    if length(kept) < n_frames
        println("dropped empty frames: ", setdiff(1:n_frames, kept) .- 1, " (0-based)")
        data    = data[:, :, kept]
        weights = weights[:, :, kept]
    end
    n_kept      = length(kept)
    data_params = DatasetParameters(data_size, n_kept, ndit, hwp_cycles, center)
    if downsample != 1
        # data: block sums (flux kept); weights: combined precision 1/Σ(1/w)
        data    = bin_slices(data,    downsample; reduce = :sum)
        weights = bin_slices(weights, downsample; reduce = :precision)
    end
    verbose && println("  data: ", size(data), "  weights: ", size(weights))

    # 4. Polarimetric coefficients with crosstalk
    verbose && println("Reading crosstalk coefficients...")
    coeffs_matrix, _, _ = read_crosstalk_coefficients(
        data_folder * "/instruments_values_with_crosstalk.txt"; ndit=ndit)
    # coeffs_matrix: (n_frames × 6) = [I₁, Q₁, U₁, I₂, Q₂, U₂]

    # 5. Dithering: one row per block of n_frames ÷ n_dither frames, read as (col2, col1)
    dithering = readdlm(data_folder * "/Ditering.txt")
    n_dither  = size(dithering, 1)
    @assert n_frames % n_dither == 0 "n_frames=$n_frames not divisible by $n_dither dithering rows"
    dither_block = n_frames ÷ n_dither
    dither_for(i) = (Float64(dithering[(i-1) ÷ dither_block + 1, 2]),
                     Float64(dithering[(i-1) ÷ dither_block + 1, 1]))

    # 6. PSF: blur (instrument) and star (leakage term)
    psf_file_suffix = sphere_psf_suffix(data_folder, psf_type)
    path_psf         = data_folder * "/PSF_parametered$(psf_file_suffix).fits"
    path_psf_centers = data_folder * "/PSF_centers$(psf_file_suffix).txt"
    path_star_psf    = data_folder * "/PSF_$(psf_star_type).fits"
    verbose && println("PSF (blur): ", path_psf)
    verbose && println("PSF (star): ", path_star_psf)

    psf_center = readdlm(path_psf_centers)
    psf        = readfits(path_psf)
    # PSF files may stack two camera kernels vertically — take first half if taller than wide
    psf_kernel = size(psf, 1) > size(psf, 2) ? (psf[1:end÷2, :]') : (psf')
    psf_c      = Float64.(psf_center[1:2])
    if downsample != 1
        # set_fft_operator only translates the PSF: bin it here, else 2× too wide
        psf_kernel = bin_map(psf_kernel, downsample; reduce = :sum)
        psf_c      = bin_coord.(psf_c, downsample)
    end
    blur       = set_fft_operator(object_params, psf_kernel, psf_c; pad_size=0)[1]

    # 7. Field transforms (ADI rotation + dithering + crosstalk)
    ker          = CatmullRomSpline(Float64, Flat)
    field_params = FieldTransformParameters[]
    @assert length(meta.rot_angles) >= n_frames "only $(length(meta.rot_angles)) angles for $n_frames frames"
    verbose && println("  angle_sign=$angle_sign, true_north_deg=$true_north_deg, epsilon_right=$eps_right (row, col)")
    for i in kept
        dy, dx = dither_for(i) ./ downsample
        trans_right = dither_both_channels ?
            (dy + eps_right[1], dx + eps_right[2]) : eps_right
        push!(field_params, FieldTransformParameters(
            ker,
            angle_sign * meta.rot_angles[i] + deg2rad(true_north_deg),        # field rotation (rad)
            (dy, dx),                                                          # dithering
            trans_right,                                                       # dithering + right-channel offset
            (coeffs_matrix[i,1], coeffs_matrix[i,2], coeffs_matrix[i,3]),    # (I, Q, U) left camera
            (coeffs_matrix[i,4], coeffs_matrix[i,5], coeffs_matrix[i,6])))   # (I, Q, U) right camera
    end
    field_transforms = load_field_transforms(object_params, data_params, field_params)

    # 8. Direct models
    H        = LinearDirectModel(object_size, (data_size..., n_kept), "intensities", field_transforms, blur)
    H_noblur = LinearDirectModel(object_size, (data_size..., n_kept), "intensities", field_transforms)

    # 9. Noise model (weights from the weight file)
    verbose && println("-> noise_model_str: ", noise_model_str)
    noise_model = string_to_noise_model(noise_model_str, dim_y, 1.0, corr_amplitude, corr_filter_size, verbose)
    if isa(noise_model, DiagonalNoise) || isa(noise_model, DiagonalAndCorrelatedNoise)
        noise_model = with_weights(noise_model, weights)
    end

    # 10. Datasets
    D     = Dataset(data, noise_model, H)
    Dstar = Dataset(data, noise_model, H_noblur)

    # 11. Leakage term, star PSF centred in the object plane
    if leakage == "psf" || isfile(path_star_psf)
        raw_star = readfits(path_star_psf)
        star_I   = ndims(raw_star) == 3 ? raw_star[:, :, 1] : raw_star
        # :sum keeps flux, as for `data`
        star_I   = bin_map(star_I, downsample; reduce = :sum)
        if size(star_I) != object_size
            padded = zeros(Float64, object_size...)
            h_psf, w_psf = size(star_I)
            r0 = div(object_size[1] - h_psf, 2) + 1
            c0 = div(object_size[2] - w_psf, 2) + 1
            padded[r0:r0+h_psf-1, c0:c0+w_psf-1] = star_I
            star_I = padded
        end
    else
        # no star PSF file (AB Aur, RY Lup): 3rd output left at zero
        star_I = zeros(Float64, object_size...)
    end
    S_star    = PolarimetricMap("intensities", star_I, zero(star_I), zero(star_I))
    if leakage == "psf"
        AS_noblur = H_noblur * S_star
    else
        # fixed stellar halo on the detector: temporal mean of the binned data
        AS_noblur = repeat(sum(Float64.(data); dims = 3) ./ n_kept, 1, 1, n_kept)
    end
    nAS       = sum(weights .* abs2.(AS_noblur))

    # 12. Object window: zero-padded n×n object, star term and data unchanged
    star_out = S_star.I
    if obj_offset !== nothing
        verbose && println("  object_size=$n_obj -> window offset $obj_offset, star at $(center .- obj_offset)")
        D        = Dataset(data, noise_model, CroppedDirectModel(H, obj_offset, n_obj))
        Dstar    = Dataset(data, noise_model, CroppedDirectModel(H_noblur, obj_offset, n_obj))
        star_out = S_star.I[obj_offset[1]+1:obj_offset[1]+n_obj, obj_offset[2]+1:obj_offset[2]+n_obj]
    end

    return D, Dstar, star_out, AS_noblur, nAS
end
