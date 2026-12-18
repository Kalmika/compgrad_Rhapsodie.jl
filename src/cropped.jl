# Object window of a direct model: H_n = H_N ∘ P_o, the object being zero outside the n×n window

"""
    CroppedDirectModel(H, offset, n)

Direct model on the n×n window at integer `offset` (rows, cols) of the object grid of `H`:
the object is zero-padded to the full grid before `H`, and the adjoint crops the window.
"""
struct CroppedDirectModel{T<:AbstractFloat, M<:LinearDirectModel{T}} <: DirectModel
    cols::NTuple{2,Int}
    rows::NTuple{3,Int}
    full::M
    offset::NTuple{2,Int}
end

CroppedDirectModel(H::LinearDirectModel{T}, offset::NTuple{2,Int}, n::Int) where {T<:AbstractFloat} =
    CroppedDirectModel{T,typeof(H)}((n, n), NTuple{3,Int}(H.rows), H, offset)

# Integer offset of the n×n window of the N×N grid that puts `center` closest to n/2
function window_offset(N::Int, n::Int, center::NTuple{2,Float64})
    n <= N || error("object_size=$n is larger than the $N×$N object grid: lower downsample")
    o = (round(Int, center[1] - n / 2), round(Int, center[2] - n / 2))
    all(0 .<= o .<= N - n) || error("object_size=$n: window at offset $o leaves the $N×$N grid (star at $center)")
    return o
end

# (offset, full object size) of a cropped model, nothing otherwise
object_window(M::CroppedDirectModel) = (M.offset, M.full.cols)
object_window(::DirectModel) = nothing

window_ranges(M::CroppedDirectModel) =
    (M.offset[1]+1:M.offset[1]+M.cols[1], M.offset[2]+1:M.offset[2]+M.cols[2])

polar_fields(S::PolarimetricMap) = (S.I, S.Q, S.U, S.Iu, S.Ip, S.θ)

# Window map zero-padded to the full object grid
function pad_map(M::CroppedDirectModel{T}, S::PolarimetricMap{T}) where {T<:AbstractFloat}
    r, c = window_ranges(M)
    full = ntuple(_ -> zeros(T, M.full.cols...), 6)
    for (dst, src) in zip(full, polar_fields(S))
        dst[r, c] .= src
    end
    return PolarimetricMap{T}(S.parameter_type, full...)
end

# Window of a full-grid map, written into dst
function crop_map!(dst::PolarimetricMap{T}, M::CroppedDirectModel{T}, S::PolarimetricMap{T}) where {T<:AbstractFloat}
    r, c = window_ranges(M)
    for (d, s) in zip(polar_fields(dst), polar_fields(S))
        d .= view(s, r, c)
    end
    return dst
end

vcreate(::Type{LazyAlgebra.Direct}, M::CroppedDirectModel{T}, x::PolarimetricMap{T},
        scratch::Bool = false) where {T<:AbstractFloat} = Array{T,3}(undef, M.rows)

vcreate(::Type{P}, M::CroppedDirectModel{T}, y::AbstractArray{T,3}, scratch::Bool = false) where
        {T<:AbstractFloat, P<:Union{LazyAlgebra.Adjoint,LazyAlgebra.Inverse}} =
    PolarimetricMap{T}(M.full.parameter_type, ntuple(_ -> Array{T,2}(undef, M.cols), 6)...)

function apply!(α::Real, ::Type{LazyAlgebra.Direct}, M::CroppedDirectModel{T}, src::PolarimetricMap{T},
                scratch::Bool, β::Real, dst::AbstractArray{T,3}) where {T<:AbstractFloat}
    @assert size(src) == M.cols
    return apply!(α, LazyAlgebra.Direct, M.full, pad_map(M, src), scratch, β, dst)
end

# Adjoint and pseudo-inverse: full-grid result, then the window
function apply!(α::Real, ::Type{P}, M::CroppedDirectModel{T}, src::AbstractArray{T,3},
                scratch::Bool, β::Real, dst::PolarimetricMap{T}) where
                {T<:AbstractFloat, P<:Union{LazyAlgebra.Adjoint,LazyAlgebra.Inverse}}
    @assert size(dst) == M.cols
    full = vcreate(P, M.full, src)
    apply!(α, P, M.full, src, scratch, β, full)
    return crop_map!(dst, M, full)
end
