module SciMLBaseMooncakeExt

using Mooncake: Mooncake
using SciMLBase: SciMLBase,
    AbstractTimeseriesSolution, AbstractNonlinearSolution, getobserved,
    AbstractDifferentiableDiscretizationMetadata, AbstractPDETimeSeriesSolution,
    AbstractPDENoTimeSolution, pde_index_cotangent, pde_call_cotangent
using SymbolicIndexingInterface: symbolic_type, NotSymbolic, variable_index,
    parameter_values
import SymbolicIndexingInterface as SII
import Mooncake: rrule!!, CoDual, zero_fcodual, @is_primitive,
    @zero_adjoint, @mooncake_overlay, MinimalCtx,
    NoPullback, NoFData, NoRData, NoTangent, fdata, rdata, zero_tangent, increment!!,
    primal, tangent, build_rrule, prepare_pullback_cache, value_and_pullback!!,
    lazy_zero_rdata, instantiate

# OverrideInitData and ODENLStepData are solver/initialization infrastructure
# embedded in ODEFunction type parameters. They are not differentiable, but their
# deeply nested type parameters (NonlinearProblem, RuntimeGeneratedFunction,
# InitializationMetadata, etc.) cause Mooncake's abstract interpretation to hang
# during type inference. Marking them NoTangent avoids generating tangent code
# for these fields entirely.
Mooncake.tangent_type(::Type{<:SciMLBase.OverrideInitData}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:SciMLBase.ODENLStepData}) = Mooncake.NoTangent

# Non-differentiable helpers — these use runtime reflection (`methods`) or
# only validate/dispatch and have no numerical gradient contribution.
@zero_adjoint MinimalCtx Tuple{typeof(SciMLBase.numargs), Any}
@zero_adjoint MinimalCtx Tuple{typeof(SciMLBase.checkkwargs), Any}
@zero_adjoint MinimalCtx Tuple{typeof(SciMLBase.isinplace), Any, Any}
@zero_adjoint MinimalCtx Tuple{typeof(SciMLBase.isinplace), Any, Any, Any}
@zero_adjoint MinimalCtx Tuple{typeof(SciMLBase.isinplace), Any, Any, Any, Any}

# `set_mooncakeoriginator_if_mooncake` is the runtime "am I being differentiated
# by Mooncake?" indicator: under non-Mooncake AD it's the identity, under
# Mooncake the `@mooncake_overlay` rewrites the forward call to return
# `MooncakeOriginator()` so downstream sensealg dispatch can branch.
#
# A previous explicit `rrule!!` returned `zero_fcodual(MooncakeOriginator())`,
# which changed the runtime CoDual's value type. Mooncake's compiled pullback
# for `DiffEqBase.var"##solve#28"` pre-allocates a `Mooncake.Stack` whose slot
# for the `originator` kwarg's CoDual is typed at the *input* type
# (`ChainRulesOriginator`); pushing the post-conversion `CoDual{MooncakeOriginator}`
# tripped `typeassert` inside Mooncake's reverse-pass machinery (errors B & C
# at `test/downstream/observables_autodiff.jl` lines 275 and 309).
#
# Treat the function as a zero-adjoint primitive instead. The `@mooncake_overlay`
# above still drives the forward return value (so downstream code sees
# `MooncakeOriginator()` as intended); `@zero_adjoint` tells Mooncake there is
# no gradient contribution and avoids allocating a stack slot for the changed
# return type, keeping the kwarg's pre-allocated stack typing consistent.
@mooncake_overlay SciMLBase.set_mooncakeoriginator_if_mooncake(x::SciMLBase.ADOriginator) = SciMLBase.MooncakeOriginator()

@zero_adjoint MinimalCtx Tuple{
    typeof(SciMLBase.set_mooncakeoriginator_if_mooncake), SciMLBase.ADOriginator,
}

# ============================================================================
# tmap and responsible_map rules for Ensemble AD
# These enable Mooncake to differentiate through ensemble solves by providing
# proper AD nesting for the mapped function.
# See: https://github.com/SciML/DiffEqBase.jl/issues/1256
# ============================================================================

# Mark tmap and responsible_map as primitives
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.tmap), Any, Vararg}
@is_primitive MinimalCtx Tuple{typeof(SciMLBase.responsible_map), Any, Vararg}

# Helper to accumulate tangents
function _accum_tangents(a::NoTangent, b::NoTangent)
    return NoTangent()
end
function _accum_tangents(a::NoTangent, b)
    return b
end
function _accum_tangents(a, b::NoTangent)
    return a
end
function _accum_tangents(a::T, b::T) where {T <: Number}
    return a + b
end
function _accum_tangents(a::Tuple, b::Tuple)
    return map(_accum_tangents, a, b)
end
function _accum_tangents(a::NamedTuple{N}, b::NamedTuple{N}) where {N}
    return NamedTuple{N}(map(_accum_tangents, values(a), values(b)))
end
function _accum_tangents(a, b)
    # Fallback: try addition
    return a + b
end

"""
    rrule!! for SciMLBase.tmap

Implements reverse-mode AD for tmap by:
1. Forward pass: Compute primals and prepare pullback caches for each element
2. Reverse pass: Read gradients from output fdata, compute input gradients via caches

Note: For vectors, Mooncake uses fdata (tangent field of CoDual) for gradients,
not rdata. The pullback receives NoRData() and must read the gradient from
the output's fdata which was modified by the downstream operation.
"""
function rrule!!(
        ::CoDual{typeof(SciMLBase.tmap)},
        f_dual::CoDual{F},
        args_dual::CoDual...
    ) where {F}
    # Extract primals and tangents (fdata)
    f = primal(f_dual)
    args = map(primal, args_dual)
    args_tangents = map(tangent, args_dual)

    n = length(args[1])

    # Compute first element to determine output type
    if n == 0
        # Empty case - infer type from function signature if possible
        T = Core.Compiler.return_type(f, Tuple{map(eltype, args)...})
        ys = Vector{T}(undef, 0)
        return zero_fcodual(ys), NoPullback(zero_fcodual(SciMLBase.tmap), f_dual, args_dual...)
    end

    # Forward pass: compute values and prepare caches
    caches = Vector{Any}(undef, n)

    # Compute first element to get the type
    arg_1 = ntuple(j -> args[j][1], length(args))
    caches[1] = prepare_pullback_cache(f, arg_1...)
    y1 = f(arg_1...)

    # Create properly typed output vector and its tangent (fdata)
    ys = Vector{typeof(y1)}(undef, n)
    ys[1] = y1
    ys_tangent = zeros(typeof(y1), n)

    # Compute remaining elements
    for i in 2:n
        arg_i = ntuple(j -> args[j][i], length(args))
        # Prepare cache for this call
        caches[i] = prepare_pullback_cache(f, arg_i...)
        # Compute primal value
        ys[i] = f(arg_i...)
    end

    # Create output CoDual - the tangent will be modified by downstream pullbacks
    ys_codual = CoDual(ys, ys_tangent)

    function tmap_pullback!!(::NoRData)
        # For vectors, gradient comes from fdata (ys_tangent), not rdata
        # The downstream operation (e.g., sum) will have modified ys_tangent

        # Compute gradients for each element and accumulate into input tangents
        Δf = NoTangent()

        for i in 1:n
            arg_i = ntuple(j -> args[j][i], length(args))
            # Get cotangent for this element from output fdata
            δ_i = ys_tangent[i]

            # Use cache to compute pullback
            _, tangents_i = value_and_pullback!!(caches[i], δ_i, f, arg_i...)
            # tangents_i is (df, darg1, darg2, ...)

            Δf = _accum_tangents(Δf, tangents_i[1])

            # Accumulate into input tangents (fdata)
            for j in 1:length(args)
                args_tangents[j][i] += tangents_i[j + 1]
            end
        end

        # Return NoRData for all args since gradients are in fdata
        Δargs = ntuple(_ -> NoRData(), length(args))
        return NoTangent(), Δf, Δargs...
    end

    return ys_codual, tmap_pullback!!
end

"""
    rrule!! for SciMLBase.responsible_map

Implements reverse-mode AD for responsible_map by:
1. Forward pass: Compute primals and prepare pullback caches for each element
2. Reverse pass: Read gradients from output fdata, compute input gradients in reverse order (for stateful f)

Note: For vectors, Mooncake uses fdata (tangent field of CoDual) for gradients,
not rdata. The pullback receives NoRData() and must read the gradient from
the output's fdata which was modified by the downstream operation.
"""
function rrule!!(
        ::CoDual{typeof(SciMLBase.responsible_map)},
        f_dual::CoDual{F},
        args_dual::CoDual...
    ) where {F}
    # Extract primals and tangents (fdata)
    f = primal(f_dual)
    args = map(primal, args_dual)
    args_tangents = map(tangent, args_dual)

    n = length(args[1])

    # Compute first element to determine output type
    if n == 0
        # Empty case - infer type from function signature if possible
        T = Core.Compiler.return_type(f, Tuple{map(eltype, args)...})
        ys = Vector{T}(undef, 0)
        return zero_fcodual(ys), NoPullback(zero_fcodual(SciMLBase.responsible_map), f_dual, args_dual...)
    end

    # Forward pass: compute values and prepare caches
    caches = Vector{Any}(undef, n)

    # Compute first element to get the type
    arg_1 = ntuple(j -> args[j][1], length(args))
    caches[1] = prepare_pullback_cache(f, arg_1...)
    y1 = f(arg_1...)

    # Create properly typed output vector and its tangent (fdata)
    ys = Vector{typeof(y1)}(undef, n)
    ys[1] = y1
    ys_tangent = zeros(typeof(y1), n)

    # Compute remaining elements
    for i in 2:n
        arg_i = ntuple(j -> args[j][i], length(args))
        # Prepare cache for this call
        caches[i] = prepare_pullback_cache(f, arg_i...)
        # Compute primal value
        ys[i] = f(arg_i...)
    end

    # Create output CoDual - the tangent will be modified by downstream pullbacks
    ys_codual = CoDual(ys, ys_tangent)

    function responsible_map_pullback!!(::NoRData)
        # For vectors, gradient comes from fdata (ys_tangent), not rdata
        # The downstream operation (e.g., sum) will have modified ys_tangent

        # Compute gradients for each element and accumulate into input tangents
        # Apply pullbacks in reverse order for correctness with stateful f
        Δf = NoTangent()

        for i in n:-1:1
            arg_i = ntuple(j -> args[j][i], length(args))
            # Get cotangent for this element from output fdata
            δ_i = ys_tangent[i]

            # Use cache to compute pullback
            _, tangents_i = value_and_pullback!!(caches[i], δ_i, f, arg_i...)
            # tangents_i is (df, darg1, darg2, ...)

            Δf = _accum_tangents(Δf, tangents_i[1])

            # Accumulate into input tangents (fdata)
            for j in 1:length(args)
                args_tangents[j][i] += tangents_i[j + 1]
            end
        end

        # Return NoRData for all args since gradients are in fdata
        Δargs = ntuple(_ -> NoRData(), length(args))
        return NoTangent(), Δf, Δargs...
    end

    return ys_codual, responsible_map_pullback!!
end

# =============================================================================
# Symbolic indexing of solutions: getindex(sol, sym)
# =============================================================================
#
# Mooncake cannot differentiate through `sol[sym]` for symbolic `sym` because
# the SymbolicIndexingInterface dispatch chain uses hash-consed symbols,
# task-local values, IdDicts, and atomic pointers — none of which are
# differentiable infrastructure. Make `getindex(::AbstractTimeseriesSolution,
# sym)` a primitive that bypasses the dispatch and:
#
# - For state variables: scatter the gradient directly into `sol.u[k][i]`
# - For observables: build a Mooncake derived rule for the observed function
#   and apply it (analogous to how `SciMLBaseChainRulesCoreExt` uses
#   `rrule_via_ad` to recurse into Zygote for the observed function).

@is_primitive MinimalCtx Tuple{typeof(getindex), AbstractTimeseriesSolution, Any}
@is_primitive MinimalCtx Tuple{
    typeof(getindex), AbstractTimeseriesSolution, Any, Integer,
}
@is_primitive MinimalCtx Tuple{
    typeof(getindex), AbstractTimeseriesSolution, AbstractVector,
}
# `sol[i::Integer]` returns the state vector at time step `i` (a different
# operation from `sol[sym]`). A dedicated, more-specific primitive routes
# integer time-step indexing to the correct scatter so the generic symbolic
# rrule above does not mistreat `i` as a state-variable index (#1325).
@is_primitive MinimalCtx Tuple{typeof(getindex), AbstractTimeseriesSolution, Integer}

# Differentiate the observed function `getter(sym, u, p, t)` once with
# Mooncake. The pullback `pb(dy)` mutates the fdata captured in the input
# CoDuals so the gradients land in the locations we control: `u_fd` for the
# state and `p_fd` for the parameters. This is the Mooncake equivalent of
# how SciMLBaseChainRulesCoreExt uses `rrule_via_ad` to recurse into Zygote.
function _run_observable_pullback(getter, s, u_jp, p, t_jp, dy)
    sig = Tuple{typeof(getter), typeof(s), typeof(u_jp), typeof(p), typeof(t_jp)}
    rule = build_rrule(sig)

    # Allocate fresh fdata for u and p so the gradient lands in known
    # buffers rather than the (possibly aliased) original tangents.
    u_fd = zero(u_jp)
    p_fd = fdata(zero_tangent(p))
    getter_cd = CoDual(getter, fdata(zero_tangent(getter)))
    sym_cd = CoDual(s, fdata(zero_tangent(s)))
    u_cd = CoDual(u_jp, u_fd)
    p_cd = CoDual(p, p_fd)
    t_cd = CoDual(t_jp, fdata(zero_tangent(t_jp)))

    _, pb = rule(getter_cd, sym_cd, u_cd, p_cd, t_cd)
    pb(dy)
    return u_fd, p_fd
end

# Accumulate parameter gradient `p_fd` (an FData) into `dest_p_tangent`
# (which may be a Tangent for immutable structs or an FData/MutableTangent
# for other layouts). We can't use Mooncake.increment!! because of type
# mismatches between Tangent and FData. Instead, walk the NamedTuple
# structure and accumulate Vector-typed leaves in place. Leaves that share a
# vector or a memory share its tangent, so each pair from `_buffers` is added once.
function _accumulate_p_fdata!(dest, src, seen = IdDict{Any, Nothing}())
    (dest isa NoFData || dest isa NoTangent || src isa NoFData || src isa NoTangent) &&
        return nothing
    if dest isa Vector{<:Real} && src isa Vector{<:Real}
        dest_buf, src_buf = _buffers(dest, src)
        haskey(seen, (dest_buf, src_buf)) && return nothing
        seen[(dest_buf, src_buf)] = nothing
        dest_buf .+= src_buf
        return nothing
    end
    # Tangent / MutableTangent use .fields; FData uses .data.
    dest_fields = if dest isa Mooncake.FData
        dest.data
    elseif dest isa Mooncake.Tangent || dest isa Mooncake.MutableTangent
        dest.fields
    else
        return nothing
    end
    src_fields = if src isa Mooncake.FData
        src.data
    elseif src isa Mooncake.Tangent || src isa Mooncake.MutableTangent
        src.fields
    else
        return nothing
    end
    for name in propertynames(dest_fields)
        hasproperty(src_fields, name) || continue
        _accumulate_p_fdata!(getfield(dest_fields, name), getfield(src_fields, name), seen)
    end
    return nothing
end

# The buffers to add for two vector tangents. From Julia 1.11 on, distinct vectors can
# share one memory (`v` and `reshape(v, 1)` from Julia 1.12 on), and Mooncake gives their
# tangents one memory too, with the primal's length and offsets, so the whole memories are
# added once. Tangents with another layout fall back to the vectors.
@static if VERSION >= v"1.11"
    function _buffers(dest::Vector, src::Vector)
        dest_mem, src_mem = dest.ref.mem, src.ref.mem
        same_layout = length(dest_mem) == length(src_mem) &&
            pointer(dest) - pointer(dest_mem) == pointer(src) - pointer(src_mem)
        return same_layout ? (dest_mem, src_mem) : (dest, src)
    end
else
    _buffers(dest::Vector, src::Vector) = (dest, src)
end

# The tangent of `prob.p` inside `sol_fdata`, the destination of the parameter
# gradient. A mutable problem (an `ODEProblem`) carries its whole tangent as a
# `MutableTangent` with `.fields`; an immutable one (a `DAEProblem`, an
# `SDEProblem`, ...) carries only the fdata of its fields as an `FData` with
# `.data`. Either way the `p` entry is what `_accumulate_p_fdata!` walks.
function _prob_p_fdata(prob_fd)
    fields = if prob_fd isa Mooncake.MutableTangent
        prob_fd.fields
    elseif prob_fd isa Mooncake.FData
        prob_fd.data
    else
        return nothing
    end
    return hasfield(typeof(fields), :p) ? fields.p : nothing
end

function _observable_pullback_at!(sol_fdata, VA, s, dy, jp)
    getter = getobserved(VA)
    u_jp = VA.u[jp]
    p = parameter_values(VA.prob)
    t_jp = VA.t[jp]

    u_fd, p_fd = _run_observable_pullback(getter, s, u_jp, p, t_jp, dy)

    # Scatter u-grad into sol_fdata.u at index jp
    u_dest = sol_fdata.data.u[jp]
    @. u_dest += u_fd

    # Propagate p-grad into sol_fdata.prob.p (if accessible).
    p_dest = _prob_p_fdata(sol_fdata.data.prob)
    p_dest === nothing || _accumulate_p_fdata!(p_dest, p_fd)
    return nothing
end

# Scatter the accumulated gradient `dy_per_timestep` (one scalar per saved
# time point) for a single symbol `s` back into `sol_fdata`. Shared between
# the scalar-symbol and vector-of-symbols `getindex` rrules.
function _scatter_symbol_timeseries!(sol_fdata, VA, s, dy_per_timestep)
    i = symbolic_type(s) != NotSymbolic() ? variable_index(VA, s) : s
    if i !== nothing
        # State variable: scatter dy_per_timestep[k] into sol_fdata.u[k][i].
        u_fd = sol_fdata.data.u
        for k in eachindex(VA.u)
            u_fd[k][i] += dy_per_timestep[k]
        end
    else
        # Observable: differentiate the observed function via a Mooncake
        # derived rule, once per saved time point.
        for k in eachindex(VA.u)
            _observable_pullback_at!(sol_fdata, VA, s, dy_per_timestep[k], k)
        end
    end
    return nothing
end

function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractTimeseriesSolution},
        sym::CoDual,
    )
    VA = sol.x
    s = sym.x
    y = VA[s]
    # Allocate a zero-initialized fdata for the output. Downstream rrules
    # (e.g. `sum`) mutate this in-place to accumulate the output gradient.
    y_fdata = zero(y)
    sol_fdata = sol.dx
    # ODESolution is an immutable struct so its rdata is a structured
    # `RData{NamedTuple}` (one entry per field, including the post-#1339
    # `resid`, `original`, `saved_subsystem`). Mooncake's pullback stack
    # `increment!!`s the existing rdata with whatever we return; returning
    # plain `NoRData()` here triggers
    # `MethodError: no method matching increment!!(::Mooncake.RData{...}, ::Mooncake.NoRData)`
    # (Error A in observables_autodiff DAE Observable function AD test).
    # Hand back a zero-initialized structured RData via `lazy_zero_rdata`.
    lzr_sol = lazy_zero_rdata(VA)

    function _scatter_pullback(::NoRData)
        _scatter_symbol_timeseries!(sol_fdata, VA, s, y_fdata)
        return (NoRData(), instantiate(lzr_sol), NoRData())
    end

    return CoDual(y, y_fdata), _scatter_pullback
end

# Integer linear indexing: under RecursiveArrayTools v4
# `AbstractVectorOfArray` subtypes `AbstractArray`, so `sol[i::Integer]`
# returns the i-th scalar element in column-major order over the
# state-by-time layout, NOT the i-th timestep vector. The forward returns
# that scalar; the pullback accumulates the scalar cotangent into the
# matching slot of `sol_fdata.data.u`. More specific than the `sym::CoDual`
# rrule above, so Julia dispatches here for integer arguments (#1325).
function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractTimeseriesSolution},
        i::CoDual{<:Integer},
    )
    VA = sol.x
    ip = i.x
    y = VA[ip]
    sol_fdata = sol.dx

    inds = Tuple(CartesianIndices(size(VA))[ip])
    front_inds = Base.front(inds)
    step_idx = last(inds)
    # See note in the symbolic getindex rrule above: `sol`'s rdata slot must
    # be a structured RData so Mooncake's `increment!!` works. Required for
    # Error C (integer time-step indexing under AD, issue #1325 testset on
    # Julia 1.10 LTS Downstream).
    lzr_sol = lazy_zero_rdata(VA)

    # `y` is a scalar (`Float64`) under linear integer indexing. Scalar
    # outputs use rdata, not fdata: their CoDual must be
    # `CoDual{Float64, NoFData}` (via `zero_fcodual`) and the pullback
    # signature receives the scalar cotangent `dy` (an rdata) directly.
    # Returning `CoDual(y, zero(y))` produces `CoDual{Float64, Float64}`,
    # which trips Mooncake's `typeassert`.
    function _scalar_pullback(dy)
        u_dest = sol_fdata.data.u[step_idx]
        u_dest[front_inds...] += dy
        return (NoRData(), instantiate(lzr_sol), NoRData())
    end

    return zero_fcodual(y), _scalar_pullback
end

# CartesianIndex linear indexing: `eachindex(::AbstractVectorOfArray)` returns
# `CartesianIndices` under RAT v4 (since the supertype is `AbstractArray`),
# so user code like `for i in eachindex(predicted); ... predicted[i] ... end`
# dispatches `getindex(::ODESolution, ::CartesianIndex{2})`. `CartesianIndex`
# is not `<:Integer`, so without this method dispatch falls through to the
# `sym::CoDual` rrule above, which treats the scalar `y::Float64` result as
# an array — producing `CoDual{Float64, Float64}` and tripping Mooncake's
# `typeassert` (`expected CoDual{Float64, NoFData}`, error C in
# `test/downstream/observables_autodiff.jl:309` "Integer time-step indexing
# under AD" testset under AutoMooncake).
function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractTimeseriesSolution},
        ci::CoDual{<:CartesianIndex},
    )
    VA = sol.x
    cip = ci.x
    y = VA[cip]
    sol_fdata = sol.dx

    inds = Tuple(cip)
    front_inds = Base.front(inds)
    step_idx = last(inds)
    lzr_sol = lazy_zero_rdata(VA)

    function _ci_pullback(dy)
        u_dest = sol_fdata.data.u[step_idx]
        u_dest[front_inds...] += dy
        return (NoRData(), instantiate(lzr_sol), NoRData())
    end

    return zero_fcodual(y), _ci_pullback
end

# Vector of symbols: `sol[[sym1, sym2, ...]]` returns a `Vector{Vector{T}}`
# where entry `k` is `[sol[sym1][k], sol[sym2][k], ...]`. We allocate a
# matching zero-initialized fdata vector and, in the pullback, transpose the
# per-timestep gradient back into per-symbol gradients before scattering via
# `_scatter_symbol_timeseries!`. Each element of `syms` is dispatched through
# the same state-vs-observable logic as the scalar rrule.
function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractTimeseriesSolution},
        syms::CoDual{<:AbstractVector},
    )
    VA = sol.x
    ss = syms.x
    y = VA[ss]
    # Preallocate per-element zero fdata matching the primal shape.
    y_fdata = [zero(yi) for yi in y]
    sol_fdata = sol.dx
    # See note in the symbolic getindex rrule above.
    lzr_sol = lazy_zero_rdata(VA)

    function _scatter_pullback_vec(::NoRData)
        nsyms = length(ss)
        nt = length(VA.u)
        # Transpose: per-symbol vector of length nt, where entry k is
        # y_fdata[k][j] for symbol j.
        for (j, s) in enumerate(ss)
            dy_j = [y_fdata[k][j] for k in 1:nt]
            _scatter_symbol_timeseries!(sol_fdata, VA, s, dy_j)
        end
        return (NoRData(), instantiate(lzr_sol), NoRData())
    end

    return CoDual(y, y_fdata), _scatter_pullback_vec
end

function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractTimeseriesSolution},
        sym::CoDual,
        j::CoDual{<:Integer},
    )
    VA = sol.x
    s = sym.x
    jp = j.x
    y = VA[s, jp]
    sol_fdata = sol.dx
    # See note in the symbolic getindex rrule above.
    lzr_sol = lazy_zero_rdata(VA)

    # Scalar output: gradient comes via dy (rdata).
    function _scatter_pullback_indexed(dy)
        i = symbolic_type(s) != NotSymbolic() ? variable_index(VA, s) : s
        if i !== nothing
            sol_fdata.data.u[jp][i] += dy
        else
            _observable_pullback_at!(sol_fdata, VA, s, dy, jp)
        end
        return (NoRData(), instantiate(lzr_sol), NoRData(), NoRData())
    end

    return zero_fcodual(y), _scatter_pullback_indexed
end

# =============================================================================
# Symbolic indexing of nonlinear (no-time) solutions: getindex(NS, sym)
# =============================================================================
#
# `AbstractNonlinearSolution` is also used by MTK as the result of DAE
# initialization (`prob.f.initialization_data.initializeprob` solved). Indexing
# such a solution with a symbolic name (`isol[w]`) goes through the same
# symbolic dispatch as the timeseries case and is not differentiable by
# Mooncake without help.
#
# Unlike the timeseries case, the observed function for a nonlinear solution
# takes only `(u, p)` (no time argument). More importantly, calling
# `getter(sym, u, p)` directly inside Mooncake's tracing is brittle: the
# `ObservedFunctionCache` does `get!(dict, value(obsvar)) do ... end`, and
# Mooncake's abstract interpretation of that get! together with the symbolic
# `obsvar` causes either:
#   - `__verify_const(::Num, ...)` errors when `sym` is a non-const global,
#   - extremely slow `build_rrule` (>15 minutes) for the cache-lookup chain,
#   - or `isequal_bsimpl` typeasserts inside `SymbolicUtils/hashconsing.jl`.
#
# The fix is to extract the inner observed function *outside* Mooncake's
# tracing — ObservedFunctionCache called with no extra arguments
# (`getter(sym)`) returns the cached generated function which takes plain
# numeric `(u, p)` arrays. We then ask Mooncake to differentiate only that
# inner numeric function, which it handles in seconds.

@is_primitive MinimalCtx Tuple{typeof(getindex), AbstractNonlinearSolution, Any}
# Integer indexing on a NonlinearSolution returns `NS.u[i]`. For ordinary
# vector-`u` solutions this is the i-th state. For 0-d / scalar-`u` solutions
# (produced e.g. by `solve(prob; save_idxs = i::Integer)`, which yields a
# `NonlinearSolution{T,0,T,...}` whose `u::T` is a scalar), `NS[i]` just
# returns that scalar. Both cases need a dedicated, more-specific
# `Integer`-tagged primitive so they bypass the symbolic-indexing rrule
# below, which only writes the gradient into the `u` fdata when that fdata
# is an `AbstractArray` and otherwise silently drops the cotangent
# (SciMLSensitivity.jl#1446: `save_idxs = 1` returning a zero gradient
# under Mooncake).
@is_primitive MinimalCtx Tuple{
    typeof(getindex), AbstractNonlinearSolution, Integer,
}

function _run_observable_pullback_no_t(getter, s, u, p, dy)
    # Resolve the inner observed function from the cache outside Mooncake's
    # tracing. Calling `ObservedFunctionCache(sym)` with no extra args returns
    # the cached `inner(u, p)` (a `GeneratedFunctionWrapper`), avoiding the
    # symbolic dispatch chain that breaks Mooncake.
    inner = getter(s)

    sig = Tuple{typeof(inner), typeof(u), typeof(p)}
    rule = build_rrule(sig)

    u_fd = zero(u)
    p_fd = fdata(zero_tangent(p))
    inner_cd = CoDual(inner, fdata(zero_tangent(inner)))
    u_cd = CoDual(u, u_fd)
    p_cd = CoDual(p, p_fd)

    _, pb = rule(inner_cd, u_cd, p_cd)
    pb(dy)
    return u_fd, p_fd
end

function _observable_pullback_no_t!(sol_fdata, NS, s, dy)
    getter = getobserved(NS)
    u = NS.u
    p = parameter_values(NS.prob)

    u_fd, p_fd = _run_observable_pullback_no_t(getter, s, u, p, dy)

    # Scatter u-grad into sol_fdata.u (a single Vector for nonlinear sols).
    u_dest = sol_fdata.data.u
    if u_dest isa Vector{<:Real} && u_fd isa Vector{<:Real}
        @. u_dest += u_fd
    end

    # Propagate p-grad into sol_fdata.prob.p (if accessible).
    p_dest = _prob_p_fdata(sol_fdata.data.prob)
    p_dest === nothing || _accumulate_p_fdata!(p_dest, p_fd)
    return nothing
end

function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractNonlinearSolution},
        sym::CoDual,
    )
    NS = sol.x
    s = sym.x
    y = NS[s]
    sol_fdata = sol.dx
    # `AbstractNonlinearSolution` is also an immutable struct in the
    # SciMLBase v3 hierarchy, so its rdata is a structured `RData`. Return
    # an instantiated zero rdata for the same reason as the timeseries
    # rrules above (avoids the `increment!!(::RData, ::NoRData)` MethodError
    # if the nonlinear-sol path becomes reachable from a Mooncake pullback
    # stack that already has a structured rdata for `sol`).
    lzr_sol = lazy_zero_rdata(NS)

    # Scalar nonlinear solutions return a scalar `y` for a scalar symbol;
    # the gradient comes back via rdata (`dy`) since scalars use rdata.
    function _scatter_pullback_ns(dy)
        i = if symbolic_type(s) != NotSymbolic()
            SII.is_variable(NS, s) ? variable_index(NS, s) : nothing
        else
            s
        end
        if i !== nothing
            # State unknown of the nonlinear problem.
            u_dest = sol_fdata.data.u
            if u_dest isa Vector{<:Real}
                u_dest[i] += dy
            end
        else
            # Observable: differentiate via the inner observed function.
            _observable_pullback_no_t!(sol_fdata, NS, s, dy)
        end
        return (NoRData(), instantiate(lzr_sol), NoRData())
    end

    return zero_fcodual(y), _scatter_pullback_ns
end

# Dedicated `Integer` rrule for `getindex(::AbstractNonlinearSolution, ::Int)`.
# Two cases:
#   (1) `NS.u` is an `AbstractArray` (the usual `NonlinearSolution{T,N>0,...}`):
#       scatter the scalar cotangent `dy` into `sol_fdata.data.u[i]`.
#   (2) `NS.u` is itself scalar (`NonlinearSolution{T,0,T,...}` from
#       `save_idxs = i::Integer`): the `u` field has no fdata
#       (`fdata_type(Float64) = NoFData`), so its gradient must travel back
#       through the rdata channel. Build a structured `RData` with `u = dy`
#       and return it in the pullback tuple.
# Without this method the more-general `(AbstractNonlinearSolution, Any)`
# primitive above catches integer indices, takes the `i !== nothing` branch
# unconditionally, and only writes through fdata; the scalar-u case
# silently drops the gradient (SciMLSensitivity.jl#1446).
function rrule!!(
        ::CoDual{typeof(getindex)},
        sol::CoDual{<:AbstractNonlinearSolution},
        i::CoDual{<:Integer},
    )
    NS = sol.x
    ip = i.x
    y = NS[ip]
    sol_fdata = sol.dx
    u_dest = sol_fdata isa NoFData ? nothing : sol_fdata.data.u
    lzr_sol = lazy_zero_rdata(NS)

    function _ns_int_pullback(dy)
        if u_dest isa AbstractArray
            u_dest[ip] += dy
            return (NoRData(), instantiate(lzr_sol), NoRData())
        else
            # Scalar-u case: route the cotangent through rdata on the `u`
            # field. `instantiate(lzr_sol)` returns a zero `RData` whose
            # `data` is a NamedTuple of per-field rdata; replace the `u`
            # entry with `dy` (the scalar cotangent) and reconstruct.
            zr = instantiate(lzr_sol)
            if zr isa Mooncake.RData && hasproperty(zr.data, :u)
                new_data = merge(zr.data, (; u = dy))
                return (NoRData(), typeof(zr)(new_data), NoRData())
            else
                # Unexpected rdata shape — return zero to stay sound rather
                # than guess at the layout. This branch is not expected to
                # be reached for the standard NonlinearSolution layout.
                return (NoRData(), zr, NoRData())
            end
        end
    end

    return zero_fcodual(y), _ns_int_pullback
end

# =============================================================================
# PDE solution wrappers
# =============================================================================
#
# The counterparts of the PDE solution rules in SciMLBaseChainRulesCoreExt, for metadata
# that subtypes `AbstractDifferentiableDiscretizationMetadata`. The wrapper `solve` builds
# shares the fdata of `original_sol` with the solver's solution and hands the rdata of
# `original_sol` back to it, so that `sol[sym]`, `sol[sym, inds...]` and `sol(args...; dv)`
# can put the cotangent the discretizer's hooks describe into it, with the observed terms
# pulled back through derived rules. The wrapper's other fields are constants of the
# wrapping, except `u`, `interp` and `prob`, where a gradient is an error. The time series
# methods also disambiguate against the `AbstractTimeseriesSolution` rules above.

const DifferentiablePDETimeSeriesSolution = AbstractPDETimeSeriesSolution{
    T, N, S, D,
} where {T, N, S, D <: AbstractDifferentiableDiscretizationMetadata}
const DifferentiablePDENoTimeSolution = AbstractPDENoTimeSolution{
    T, N, S, D,
} where {T, N, S, D <: AbstractDifferentiableDiscretizationMetadata}
const DifferentiablePDESolution = Union{
    DifferentiablePDETimeSeriesSolution, DifferentiablePDENoTimeSolution,
}

# The metadata, which the problem and the wrapped solution carry, describes the
# discretization and is a constant of the solve.
Mooncake.tangent_type(::Type{<:AbstractDifferentiableDiscretizationMetadata}) = Mooncake.NoTangent

# Whether a tangent, or its fdata or rdata, holds a nonzero number.
_has_gradient(x::Union{AbstractFloat, Complex{<:AbstractFloat}}) = !iszero(x)
function _has_gradient(x::AbstractArray{<:Union{AbstractFloat, Complex{<:AbstractFloat}}})
    return any(!iszero, x)
end
_has_gradient(x::AbstractArray) = any(i -> isassigned(x, i) && _has_gradient(x[i]), eachindex(x))
_has_gradient(x::Union{Tuple, NamedTuple}) = any(_has_gradient, x)
_has_gradient(x::Union{Mooncake.Tangent, Mooncake.MutableTangent}) = _has_gradient(x.fields)
_has_gradient(x::Union{Mooncake.FData, Mooncake.RData}) = _has_gradient(x.data)
_has_gradient(::Any) = false

# Only `original_sol` carries a gradient back; `u`, `interp` and `prob` are reached through
# the rules below, so a gradient on them means a path that has no rule, and it is an error
# rather than a zero, as in SciMLBaseChainRulesCoreExt.
function _check_unreached_fields(fd, rd)
    for x in (fd, rd), field in (:u, :interp, :prob)
        x isa Union{Mooncake.FData, Mooncake.RData} && hasfield(typeof(x.data), field) || continue
        _has_gradient(getfield(x.data, field)) && throw(
            ArgumentError(
                "Reverse-mode differentiation reaches a PDE solution through `sol[sym]` and `sol(args...)`; the `$field` field of the solution has no rule."
            )
        )
    end
    return nothing
end

for W in (:PDETimeSeriesSolution, :PDENoTimeSolution)
    @eval begin
        @is_primitive MinimalCtx Tuple{
            Type{SciMLBase.$W}, Any, AbstractDifferentiableDiscretizationMetadata,
        }
        function rrule!!(
                ::CoDual{Type{SciMLBase.$W}}, sol::CoDual,
                metadata::CoDual{<:AbstractDifferentiableDiscretizationMetadata}
            )
            A = SciMLBase.$W(sol.x, metadata.x)
            # Wrapping a wrapper is the identity.
            A === sol.x && return sol, dA -> (NoRData(), dA, NoRData())
            fd = fdata(zero_tangent(A))
            fd = typeof(fd)(merge(fd.data, (; original_sol = sol.dx)))
            lzr_sol = lazy_zero_rdata(sol.x)
            function wrapper_pullback(dA)
                _check_unreached_fields(fd, dA)
                dsol = dA isa Mooncake.RData ? dA.data.original_sol : instantiate(lzr_sol)
                return NoRData(), dsol, NoRData()
            end
            return CoDual(A, fd), wrapper_pullback
        end
    end
end

# The observed terms are pulled back once per term, through one cache per function.
function _pullback_observed(caches, f, δ, args...)
    cache = get!(() -> prepare_pullback_cache(f, args...), caches, f)
    return last(value_and_pullback!!(cache, δ, f, args...))
end

# Add the cotangent `dp` of the parameters `sol.prob.p` to the solution. A mutable problem,
# such as an `ODEProblem`, holds it whole; an immutable one, such as a `DAEProblem`, holds
# its fdata, and its rdata, that of a number for instance, goes into `rA`, the rdata of the
# wrapper.
function _accumulate_parameters!(rA, sol_fdata, dp)
    prob_fd = sol_fdata.data.prob
    if prob_fd isa Mooncake.MutableTangent
        prob_fd.fields = merge(prob_fd.fields, (; p = increment!!(prob_fd.fields.p, dp)))
        return rA
    end
    prob_fd isa Mooncake.FData && increment!!(prob_fd.data.p, fdata(dp))
    rdp = rdata(dp)
    rdp isa NoRData && return rA
    rsol = rA.data.original_sol
    rprob = rsol.data.prob
    rprob = typeof(rprob)(merge(rprob.data, (; p = increment!!(rprob.data.p, rdp))))
    rsol = typeof(rsol)(merge(rsol.data, (; prob = rprob)))
    return typeof(rA)(merge(rA.data, (; original_sol = rsol)))
end

# Add the cotangent of `A.original_sol` that a hook describes to the fdata of `A` and to
# `rA`, its rdata, and return the latter.
function _accumulate_original_sol!(A::CoDual, c, rA)
    c === nothing && return rA
    sol = A.x.original_sol
    sol_fdata = A.dx.data.original_sol
    hastime = sol isa AbstractTimeseriesSolution
    u_fd = sol_fdata.data.u
    if c.u !== nothing
        if hastime
            for k in eachindex(u_fd)
                u_fd[k] .+= c.u[k]
            end
        else
            u_fd .+= c.u
        end
    end
    isempty(c.observed) && return rA
    p = parameter_values(sol)
    dp = zero_tangent(p)
    caches = IdDict{Any, Any}()
    for term in c.observed
        if hastime
            f, k, δ = term
            _, du, dpk, _ = _pullback_observed(caches, f, δ, sol.u[k], p, sol.t[k])
            u_fd[k] .+= du
        else
            f, δ = term
            _, du, dpk = _pullback_observed(caches, f, δ, sol.u, p)
            u_fd .+= du
        end
        dp = increment!!(dp, dpk)
    end
    return _accumulate_parameters!(rA, sol_fdata, dp)
end

function _pde_getindex_rrule(A::CoDual, sym::CoDual, inds::CoDual...)
    s = primal(sym)
    is = map(primal, inds)
    y = zero_fcodual(primal(A)[s, is...])
    lzr_A = lazy_zero_rdata(primal(A))
    function pde_getindex_pullback(dy)
        Δ = tangent(y.dx, dy)
        if !isempty(is)
            # `sol[sym, inds...]` is `sol[sym][inds...]` in the interface.
            Δfield = fill!(similar(primal(A)[s]), 0)
            view(Δfield, is...) .+= Δ  # accumulates over a repeated index
            Δ = Δfield
        end
        c = pde_index_cotangent(primal(A), s, Δ)
        rA = _accumulate_original_sol!(A, c, instantiate(lzr_A))
        return (NoRData(), rA, NoRData(), map(_ -> NoRData(), inds)...)
    end
    return y, pde_getindex_pullback
end

# `sol[sym]` of a time series is a primitive through the `AbstractTimeseriesSolution`
# declarations above; the last declaration here disambiguates against them.
@is_primitive MinimalCtx Tuple{typeof(getindex), DifferentiablePDENoTimeSolution, Vararg}
@is_primitive MinimalCtx Tuple{
    typeof(getindex), DifferentiablePDETimeSeriesSolution, Any, Any, Vararg,
}
@is_primitive MinimalCtx Tuple{
    typeof(getindex), DifferentiablePDETimeSeriesSolution, Any, Integer,
}

for Tsym in (:Any, :Integer, :CartesianIndex, :AbstractVector)
    @eval function rrule!!(
            ::CoDual{typeof(getindex)}, A::CoDual{<:DifferentiablePDETimeSeriesSolution},
            sym::CoDual{<:$Tsym}
        )
        return _pde_getindex_rrule(A, sym)
    end
end
function rrule!!(
        ::CoDual{typeof(getindex)}, A::CoDual{<:DifferentiablePDETimeSeriesSolution},
        sym::CoDual, j::CoDual{<:Integer}
    )
    return _pde_getindex_rrule(A, sym, j)
end
function rrule!!(
        ::CoDual{typeof(getindex)}, A::CoDual{<:DifferentiablePDETimeSeriesSolution},
        sym::CoDual, ind::CoDual, inds::CoDual...
    )
    return _pde_getindex_rrule(A, sym, ind, inds...)
end
function rrule!!(
        ::CoDual{typeof(getindex)}, A::CoDual{<:DifferentiablePDENoTimeSolution},
        sym::CoDual, inds::CoDual...
    )
    return _pde_getindex_rrule(A, sym, inds...)
end

# The cotangent of an argument of `sol(args...)`: rdata for a number, and accumulated into the
# fdata of an `Array`. Any other array, a view or a range for instance, takes it through
# Mooncake's pullback of `collect`, which carries it on to what the array is made of. An
# argument without a tangent, an integer for instance, takes none.
function _call_arg_rdata!(x::CoDual, Δ)
    xp = primal(x)
    rd = instantiate(lazy_zero_rdata(xp))
    Δ === nothing && return rd
    xp isa Number && return rd isa NoRData ? rd : convert(typeof(rd), Δ)
    xp isa AbstractArray && Mooncake.tangent_type(eltype(xp)) !== NoTangent || return rd
    if tangent(x) isa Array
        tangent(x) .+= Δ
        return rd
    end
    Δx = convert(Array{eltype(xp)}, Δ)
    _, (_, dx) = value_and_pullback!!(prepare_pullback_cache(collect, xp), Δx, collect, xp)
    increment!!(tangent(x), fdata(dx))
    return rdata(dx)
end

function _pde_call_rrule(A::CoDual, args::Tuple, kwargs::NamedTuple)
    issubset(keys(kwargs), (:dv,)) || throw(
        ArgumentError(
            "Reverse-mode differentiation of `sol(args...; kwargs...)` covers the `dv` keyword only, got $(keys(kwargs))."
        )
    )
    xs = map(primal, args)
    y = zero_fcodual(primal(A)(xs...; kwargs...))
    dv = get(kwargs, :dv, nothing)
    lzr_A = lazy_zero_rdata(primal(A))
    function pde_call_pullback(dy)
        c, Δargs = pde_call_cotangent(primal(A), xs, dv, tangent(y.dx, dy))
        rA = _accumulate_original_sol!(A, c, instantiate(lzr_A))
        return (rA, map(_call_arg_rdata!, args, Tuple(Δargs))...)
    end
    return y, pde_call_pullback
end

const PDECallArgument = Union{Number, AbstractArray, Colon}

@is_primitive MinimalCtx Tuple{DifferentiablePDESolution, Vararg{PDECallArgument}}
function rrule!!(A::CoDual{<:DifferentiablePDESolution}, args::CoDual{<:PDECallArgument}...)
    return _pde_call_rrule(A, args, (;))
end

@is_primitive MinimalCtx Tuple{
    typeof(Core.kwcall), NamedTuple, DifferentiablePDESolution, Vararg{PDECallArgument},
}
function rrule!!(
        ::CoDual{typeof(Core.kwcall)}, kwargs::CoDual{<:NamedTuple},
        A::CoDual{<:DifferentiablePDESolution}, args::CoDual{<:PDECallArgument}...
    )
    y, pde_call_pullback = _pde_call_rrule(A, args, primal(kwargs))
    lzr_kwargs = lazy_zero_rdata(primal(kwargs))
    kwcall_pullback(dy) = (NoRData(), instantiate(lzr_kwargs), pde_call_pullback(dy)...)
    return y, kwcall_pullback
end

# NOTE: The ChainRules extension also defines rrules for constructors
# (SDEProblem, ODESolution, RODESolution, IntervalNonlinearProblem,
# EnsembleSolution) and for `getproperty(::NonlinearProblem, ::Symbol)`.
# These are Zygote-specific workarounds for how Zygote handles mutable
# struct field accumulation and constructor tracing. Mooncake's MutableTangent
# handles struct construction and field access with proper cache reset
# semantics natively, so those rrules are not needed on the Mooncake path.

end
