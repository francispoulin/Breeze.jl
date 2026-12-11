#####
##### Which transpose the GPU y-FFTs of a pressure solver use.
#####
##### On a GPU, every Oceananigans transform along y alone permutes its array with (2, 1, 3) before
##### and after the FFT. The Oceananigans `cutensor-transpose` branch stores what
##### `Solvers.plan_transpose` returns in each transform's `transpose_dims` field: the permutation
##### itself (run by `batched_transpose!`), or, when cuTENSOR is loaded before the solver is built,
##### a `CuTensorTranspose` of cuTENSOR plans built once (OceananigansCUTENSORExt).
#####
##### `load_cutensor()` loads cuTENSOR and returns the extension. `transpose_labels(solver)` lists how
##### each transposing transform of `solver` transposes, to print and check which path a run takes.
#####

using Oceananigans.Solvers: Solvers

function load_cutensor()
    @eval Main using cuTENSOR
    extension = Base.get_extension(Oceananigans, :OceananigansCUTENSORExt)
    isnothing(extension) &&
        error("OceananigansCUTENSORExt did not load: use an Oceananigans with the cutensor-transpose branch and an environment with cuTENSOR")
    return extension
end

transpose_label(permutation::Tuple) = "permutation" * replace(string(permutation), " " => "")
transpose_label(transpose) = string(nameof(typeof(transpose)))

# Only Oceananigans and Breeze objects, tuples and named tuples are searched, so the walk never
# descends into arrays, CUDA handles, communicators or types.
function searched(object)
    object isa Union{Tuple, NamedTuple} && return true
    object isa Union{AbstractArray, Type, Function} && return false
    root = Base.moduleroot(parentmodule(typeof(object)))
    return root === Oceananigans || root === Breeze
end

function transpose_labels(object, labels = String[], seen = IdDict{Any, Nothing}())
    if object isa Solvers.DiscreteTransform
        isnothing(object.transpose_dims) || push!(labels, transpose_label(object.transpose_dims))
        return labels
    end

    searched(object) || return labels
    if ismutable(object)
        haskey(seen, object) && return labels
        seen[object] = nothing
    end

    for name in fieldnames(typeof(object))
        isdefined(object, name) && transpose_labels(getfield(object, name), labels, seen)
    end

    return labels
end
