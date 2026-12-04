"""
    enable_interpolation_sensitivitymode(interp)

Return an interpolation object configured for sensitivity analysis.

Solver packages that own a concrete [`AbstractDiffEqInterpolation`](@ref) subtype
may specialize this hook when sensitivity analysis requires a different
interpolation behavior. Preserve the interpolation data where possible, but mark
or replace paths that are invalid for a reconstructed adjoint solution. The
fallback leaves interpolation types without sensitivity-specific behavior
unchanged; `nothing` passes through as `nothing`.

!!! warning "Developer API, not user API"
    Sensitivity implementations may extend this hook. Application code should
    select a sensitivity algorithm rather than call it directly.

# Example
```julia
function SciMLBase.enable_interpolation_sensitivitymode(interp::MyInterpolation)
    return MyInterpolation(interp.t, interp.u; sensitivitymode = true)
end
```
"""
function enable_interpolation_sensitivitymode end

enable_interpolation_sensitivitymode(interp::Nothing) = nothing

# Pass through should be deprecated in the future, made for backwards compat
enable_interpolation_sensitivitymode(interp::AbstractDiffEqInterpolation) = interp

"""
$(TYPEDEF)

Marker type indicating that a solution's standard dense interpolation was disabled
because the solution was produced during sensitivity analysis.

Some non-AD sensitivity algorithms cannot safely differentiate through the
solver's native dense interpolation. Such solutions use `SensitivityInterpolation`
as their `interp` field so interpolation attempts can produce a targeted error
message instead of silently returning values from an unsupported interpolation
path. Save the needed time points directly with `saveat`, use `dense = false`
when linear or constant interpolation is sufficient, or choose a sensitivity
algorithm that differentiates through the solver when dense interpolation is
required.
"""
struct SensitivityInterpolation end

"""
$(TYPEDEF)

Third-order Hermite interpolation data for time-series SciML solutions.

`HermiteInterpolation` stores saved independent-variable values `t`, saved
solution values `u`, and saved derivatives `du`. It is callable through the
solution interpolation interface and supports derivative requests up to the
cubic polynomial's third derivative. Differential equation solvers use this when
they can provide derivative information at saved points and want solution calls
such as `sol(t)` to use Hermite reconstruction.

The `sensitivitymode` flag records whether the interpolation object has been
marked for sensitivity-aware behavior. Sensitivity handling may restrict which
interpolation paths are available; callers usually set this indirectly through
solver or sensitivity-algorithm options rather than constructing it manually.
"""
struct HermiteInterpolation{T1, T2, T3} <: AbstractDiffEqInterpolation
    t::T1
    u::T2
    du::T3
    sensitivitymode::Bool
end

function HermiteInterpolation(t, u, du; sensitivitymode = false)
    return HermiteInterpolation(t, u, du, sensitivitymode)
end

function enable_interpolation_sensitivitymode(interp::HermiteInterpolation)
    return HermiteInterpolation(interp.t, interp.u, interp.du, true)
end

"""
$(TYPEDEF)

First-order linear interpolation data for time-series SciML solutions.

`LinearInterpolation` stores saved independent-variable values `t` and saved
solution values `u`. It reconstructs values between adjacent saved points with
piecewise linear interpolation and supports first-derivative requests by
returning the segment slope where that operation is defined.

The `sensitivitymode` flag records whether sensitivity-aware behavior has been
enabled for the interpolation object. Linear interpolation is the standard
fallback when dense solver-specific interpolation is unavailable but saved values
can still be connected between time points.
"""
struct LinearInterpolation{T1, T2} <: AbstractDiffEqInterpolation
    t::T1
    u::T2
    sensitivitymode::Bool
end

function LinearInterpolation(t, u; sensitivitymode = false)
    return LinearInterpolation(t, u, sensitivitymode)
end

function enable_interpolation_sensitivitymode(interp::LinearInterpolation)
    return LinearInterpolation(interp.t, interp.u, true)
end

"""
$(TYPEDEF)

Piecewise constant interpolation data for time-series SciML solutions.

`ConstantInterpolation` stores saved independent-variable values `t` and saved
solution values `u`. It reconstructs values by holding the selected saved value
constant across each interval, with the interval side controlled by the
interpolation `continuity` argument. Derivative requests return zero for the
piecewise constant reconstruction where supported.

The `sensitivitymode` flag records whether sensitivity-aware behavior has been
enabled for the interpolation object. Constant interpolation is useful for
discrete-time states, zero-order-hold outputs, and solution objects whose saved
values should not be smoothed between time points.
"""
struct ConstantInterpolation{T1, T2} <: AbstractDiffEqInterpolation
    t::T1
    u::T2
    sensitivitymode::Bool
end

function ConstantInterpolation(t, u; sensitivitymode = false)
    return ConstantInterpolation(t, u, sensitivitymode)
end

function enable_interpolation_sensitivitymode(interp::ConstantInterpolation)
    return ConstantInterpolation(interp.t, interp.u, true)
end

"""
$(TYPEDEF)

Runtime-switched fallback interpolation for time-series SciML solutions.

`BasicInterpolation` is a single concrete type that covers both dense and
non-dense solutions, choosing the reconstruction at *runtime* through the
`dense` field rather than by the object's type: when `dense` is `true` it
reconstructs values with third-order Hermite interpolation (using the stored
derivatives `du`), and when `dense` is `false` it uses piecewise linear
interpolation. It stores saved independent-variable values `t`, saved solution
values `u`, and saved derivatives `du`, and it is callable through the standard
solution interpolation interface.

The point of this type is *type invariance*: the concrete type of a
`BasicInterpolation` does not depend on whether the solve was dense. A solver
wrapper that emits `BasicInterpolation` for both dense and non-dense solves
produces solutions whose concrete type is identical across those save settings,
so downstream code can hold a concretely-typed solution field and reassign it
across re-solves with different save arguments (for example checkpointing in
adjoint sensitivity analysis) without a type change.

Preserving that invariance requires that `du` always be the **same container
type** regardless of `dense`. When constructing a non-dense `BasicInterpolation`,
pass an empty container of the same type that a dense solve would use (e.g. an
empty `Vector` of the derivative element type) rather than `nothing`, so that
`typeof` is stable across dense and non-dense solutions of the same problem. The
non-dense path never reads `du`, so its contents are irrelevant when
`dense = false`; only its type matters.

The `sensitivitymode` flag records whether sensitivity-aware behavior has been
enabled; as with the other interpolation types it is normally set indirectly
through solver or sensitivity-algorithm options rather than manually.

Both modes evaluate the same interpolation kernels used by
[`HermiteInterpolation`](@ref) and [`LinearInterpolation`](@ref), so results are
identical to using those types directly in the corresponding mode. The `dense`
branch happens inside the interpolation methods — no wrapper object is
constructed and both branches return values of the same type, so calls are
type-stable and allocation-free on the in-place paths.

The `guesser` field holds a `FindFirstFunctions.Guesser` over `t` that
warm-starts the interval search of scalar interpolation calls (its only state
is a `Ref`, so the struct stays immutable and the concrete type still depends
only on the container types). Correlated access patterns — adjoint solves
sweeping time monotonically, `saveat` post-processing — thereby skip the
per-call bisection. The guesser decides at construction whether `t` is evenly
spaced enough for a linear-extrapolation guess; either way every lookup
returns exact `searchsortedfirst` results, so the guess quality only affects
speed, never values. Constructors build it automatically; pass one explicitly
only to share state across reconstructions (as
[`enable_interpolation_sensitivitymode`](@ref) does).
"""
struct BasicInterpolation{tType, uType, duType} <: AbstractDiffEqInterpolation
    t::tType
    u::uType
    du::duType
    dense::Bool
    sensitivitymode::Bool
    guesser::Guesser{tType}
end

function BasicInterpolation(t, u, du, dense; sensitivitymode = false)
    return BasicInterpolation(t, u, du, dense, sensitivitymode, Guesser(t))
end

function BasicInterpolation(t, u, du, dense::Bool, sensitivitymode::Bool)
    return BasicInterpolation(t, u, du, dense, sensitivitymode, Guesser(t))
end

function enable_interpolation_sensitivitymode(interp::BasicInterpolation)
    return BasicInterpolation(
        interp.t, interp.u, interp.du, interp.dense, true, interp.guesser
    )
end

"""
    interp_summary(interp)

Return a short human-readable `String` describing the interpolation used by a solution,
e.g. `"3rd order Hermite"`. Accepts an [`AbstractDiffEqInterpolation`](@ref), an
[`AbstractSciMLSolution`](@ref) (in which case its `interp` field is summarized), or
`nothing` (no interpolation). Used when printing solutions.
"""
interp_summary(::AbstractDiffEqInterpolation) = "Unknown"
interp_summary(::HermiteInterpolation) = "3rd order Hermite"
interp_summary(::LinearInterpolation) = "1st order linear"
interp_summary(::ConstantInterpolation) = "Piecewise constant interpolation"
interp_summary(id::BasicInterpolation) = id.dense ? "3rd order Hermite" : "1st order linear"
interp_summary(::Nothing) = "No interpolation"
interp_summary(sol::AbstractSciMLSolution) = interp_summary(sol.interp)

const SENSITIVITY_INTERP_MESSAGE = """
Standard interpolation is disabled due to sensitivity analysis being
used for the gradients. Only linear and constant interpolations are
compatible with non-AD sensitivity analysis calculations. Either
utilize tooling like saveat to avoid post-solution interpolation, use
the keyword argument dense=false for linear or constant interpolations,
or use the keyword argument sensealg=SensitivityADPassThrough() to revert
to AD-based derivatives.
"""

# `deriv` is passed as a `Type` (e.g. `Val{1}`), which Julia heuristically does
# not specialize on for an unannotated slot; the `::D ... where {D}` forces
# specialization so the inner interpolation call is statically dispatched
# instead of boxing its arguments on every call.
function (id::HermiteInterpolation)(
        tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation(tvals, id, idxs, deriv, p, continuity)
end
function (id::HermiteInterpolation)(
        val, tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation!(val, tvals, id, idxs, deriv, p, continuity)
end
function (id::LinearInterpolation)(
        tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation(tvals, id, idxs, deriv, p, continuity)
end
function (id::LinearInterpolation)(
        val, tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation!(val, tvals, id, idxs, deriv, p, continuity)
end
function (id::ConstantInterpolation)(
        tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation(tvals, id, idxs, deriv, p, continuity)
end
function (id::ConstantInterpolation)(
        val, tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation!(val, tvals, id, idxs, deriv, p, continuity)
end
function (id::BasicInterpolation)(
        tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation(tvals, id, idxs, deriv, p, continuity)
end
function (id::BasicInterpolation)(
        val, tvals, idxs, deriv::D, p, continuity::Symbol = :left
    ) where {D}
    return interpolation!(val, tvals, id, idxs, deriv, p, continuity)
end

# Interval search routed through FindFirstFunctions, mirroring what
# SciML/OrdinaryDiffEq.jl#3826 did for OrdinaryDiffEqCore. Branching on the
# direction keeps each call on a concrete const ordering — a runtime
# `rev::Bool` kwarg would box a value-dependent ordering union on every call.
# Every strategy returns exact `Base.searchsortedfirst` results; only lookup
# speed differs.
@inline function fff_searchsortedfirst(t, tval, guess::Integer, tdir)
    return if tdir < 0
        searchsorted_first(KIND_BRACKET_GALLOP, t, tval, guess; order = Base.Order.Reverse)
    else
        searchsorted_first(KIND_BRACKET_GALLOP, t, tval, guess; order = Base.Order.Forward)
    end
end

# Scalar-path search. `BasicInterpolation` warm-starts from its `Guesser`
# (linear-extrapolation guess on evenly spaced grids, previous hit otherwise),
# which turns the correlated lookups of adjoint sweeps and `saveat`
# post-processing into O(1) instead of a fresh bisection. The legacy types
# carry no hint state (their positional constructors and field layouts are
# public API constructed across the ecosystem) and use the plain search.
@inline function scalar_searchsortedfirst(g::Guesser, t, tval, tdir)
    return if tdir < 0
        searchsorted_first(GuesserHint(g), t, tval; order = Base.Order.Reverse)
    else
        searchsorted_first(GuesserHint(g), t, tval; order = Base.Order.Forward)
    end
end
@inline function scalar_searchsortedfirst(::Nothing, t, tval, tdir)
    return fff_searchsortedfirst(t, tval, firstindex(t), tdir)
end

@inline interp_search_hint(id) = nothing
@inline interp_search_hint(id::BasicInterpolation) = id.guesser

# Returns `(i, k)`: the saved state `k` when `k > 0`, else the interval t[i-1] to t[i]
@inline function interp_index(t, tval, i, deriv::D, continuity) where {D}
    # isless orders -0.0 before 0.0, so the search can land past an equal time
    while i > firstindex(t) && t[i - 1] == tval
        i -= 1
    end
    t[i] != tval && return i, 0
    deriv == Val{0} && continuity != :right && return i, i
    lasti = lastindex(t)
    j = i
    while j < lasti && t[j + 1] == tval
        j += 1
    end
    if deriv == Val{0}
        return i, j
    elseif i == j && lasti > 1
        return max(i, 2), 0
    elseif continuity == :right
        return j < lasti ? (j + 1, 0) : (j, j)
    else
        return i > 1 ? (i, 0) : (i, i)
    end
end

@inline function hermite_node_derivative(Θ, dt, u, du)
    # Use the interval arithmetic for promotion without evaluating a zero-width interval.
    y, dy = zero(u), zero(du)
    result = hermite_interpolant(Θ, dt, y, y, dy, dy, nothing, Val{1})
    return convert(typeof(result), du)
end

@inline function hermite_node_derivative(Θ, dt, u::AbstractArray, du::AbstractArray)
    return hermite_node_derivative.(Θ, dt, u, du)
end

@inline has_integer_leaves(::Type{T}) where {T} = T <: Integer
@inline has_integer_leaves(::Type{<:AbstractArray{T}}) where {T} = has_integer_leaves(T)

# Integer containers cannot hold fractional slopes, so batches of those take this type
@inline function batch_slope_prototype(id, deriv::D) where {D}
    if deriv == Val{1} && has_integer_leaves(eltype(id.u)) &&
            (id isa HermiteInterpolation || id isa BasicInterpolation && id.dense)
        dt = oneunit(first(id.t) - first(id.t))
        return hermite_node_derivative(zero(dt / dt), dt, first(id.u), first(id.du))
    end
    return nothing
end

@inline independent_copy(x) = x
@inline independent_copy(x::AbstractArray) = independent_copy.(x)

# `copyto!` would leave `out` sharing the inner arrays of a nested `du`
@inline function copy_node_derivative!(out, du)
    eltype(du) <: Number && return copyto!(out, du)
    return out .= independent_copy.(du)
end

function node_derivative(id, tval, k, idxs, ::Type{Val{D}}; typed_slice = true) where {D}
    id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
    if D == 1 && (id isa HermiteInterpolation || id isa BasicInterpolation && id.dense)
        u, du, tk = id.u[k], id.du[k], id.t[k]
        dt = oneunit(tk - tk)
        Θ = zero((tval - tk) / dt)
        if typed_slice && idxs !== nothing && !(idxs isa Number)
            out = similar(u, axes(idxs))
            @views @. out = hermite_node_derivative(Θ, dt, u[idxs], du[idxs])
            return out
        end
        # Not broadcast here: Julia 1.10 infers `Any` through the recursive method
        idxs === nothing && return hermite_node_derivative(Θ, dt, u, du)
        return hermite_node_derivative(Θ, dt, u[idxs], du[idxs])
    elseif D == 1 && id isa ConstantInterpolation
        return interpolant(nothing, id, nothing, id.u[k], id.u[k], idxs, Val{1})
    end
    return node_derivative_error(id.t[k], D)
end

function node_derivative!(out, id, tval, k, idxs, ::Type{Val{D}}) where {D}
    id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
    if D == 1 && id isa ConstantInterpolation
        return interpolant!(out, nothing, id, nothing, id.u[k], id.u[k], idxs, Val{1})
    end
    out === nothing && return node_derivative(id, tval, k, idxs, Val{D}; typed_slice = false)
    if D == 1 && (id isa HermiteInterpolation || id isa BasicInterpolation && id.dense)
        du = idxs === nothing ? id.du[k] : view(id.du[k], idxs)
        return copy_node_derivative!(out, du)
    end
    return node_derivative_error(id.t[k], D)
end

@noinline function node_derivative_error(tk, D)
    return error("Solution interpolation cannot compute the order $D derivative at t = $tk: no saved interval is adjacent to the state saved there on the requested side (a single timepoint, or a duplicated first or last timepoint).")
end

@inline function interpolation(
        tvals, id::I, idxs, deriv::D, p,
        continuity::Symbol = :left
    ) where {I, D}
    t = id.t
    u = id.u
    (id isa HermiteInterpolation || id isa BasicInterpolation) && (du = id.du)
    tdir = sign(t[end] - t[1])
    idx = sortperm(tvals, rev = tdir < 0)
    ifirst = 1
    t[end] == t[1] && (tvals[idx[1]] != t[1] || tvals[idx[end]] != t[1]) &&
        error("Solution interpolation cannot extrapolate from a single timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tvals[idx[end]] > tdir * t[end] &&
        error("Solution interpolation cannot extrapolate past the final timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tvals[idx[1]] < tdir * t[1] &&
        error("Solution interpolation cannot extrapolate before the first timepoint. Either start solving earlier or use the local extrapolation from the integrator interface.")
    slope = batch_slope_prototype(id, deriv)
    if idxs isa Number
        vals = Vector{eltype(slope === nothing ? first(u) : slope)}(undef, length(tvals))
    elseif idxs isa AbstractVector
        vals = Vector{Vector{eltype(first(u))}}(undef, length(tvals))
    else
        vals = Vector{slope === nothing ? eltype(u) : typeof(slope)}(undef, length(tvals))
    end
    for j in idx
        tval = tvals[j]
        ifirst = fff_searchsortedfirst(t, tval, clamp(ifirst, firstindex(t), lastindex(t)), tdir)
        i, k = interp_index(t, tval, ifirst, deriv, continuity)
        if k > 0 && deriv == Val{0}
            if idxs === nothing
                vals[j] = u[k]
            else
                vals[j] = u[k][idxs]
            end
        elseif k > 0
            vals[j] = node_derivative(id, tval, k, idxs, deriv)
        else
            id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
            dt = t[i] - t[i - 1]
            Θ = (tval - t[i - 1]) / dt
            idxs_internal = idxs
            if id isa HermiteInterpolation
                vals[j] = interpolant(
                    Θ, id, dt, u[i - 1], u[i], du[i - 1], du[i],
                    idxs_internal, deriv
                )
            elseif id isa BasicInterpolation
                vals[j] = if id.dense
                    hermite_interpolant(
                        Θ, dt, u[i - 1], u[i], du[i - 1], du[i],
                        idxs_internal, deriv
                    )
                else
                    linear_interpolant(Θ, dt, u[i - 1], u[i], idxs_internal, deriv)
                end
            else
                vals[j] = interpolant(Θ, id, dt, u[i - 1], u[i], idxs_internal, deriv)
            end
        end
    end
    return DiffEqArray(vals, tvals)
end

"""
$(SIGNATURES)

Get the value at tvals where the solution is known at the
times t (sorted), with values u and derivatives ks
"""
@inline function interpolation!(
        vals, tvals, id::I, idxs, deriv::D, p,
        continuity::Symbol = :left
    ) where {I, D}
    t = id.t
    u = id.u
    (id isa HermiteInterpolation || id isa BasicInterpolation) && (du = id.du)
    tdir = sign(t[end] - t[1])
    idx = sortperm(tvals, rev = tdir < 0)
    ifirst = 1
    t[end] == t[1] && (tvals[idx[1]] != t[1] || tvals[idx[end]] != t[1]) &&
        error("Solution interpolation cannot extrapolate from a single timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tvals[idx[end]] > tdir * t[end] &&
        error("Solution interpolation cannot extrapolate past the final timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tvals[idx[1]] < tdir * t[1] &&
        error("Solution interpolation cannot extrapolate before the first timepoint. Either start solving earlier or use the local extrapolation from the integrator interface.")
    for j in idx
        tval = tvals[j]
        ifirst = fff_searchsortedfirst(t, tval, clamp(ifirst, firstindex(t), lastindex(t)), tdir)
        i, k = interp_index(t, tval, ifirst, deriv, continuity)
        if k > 0 && deriv == Val{0}
            if idxs === nothing
                vals[j] = u[k]
            else
                vals[j] = u[k][idxs]
            end
        elseif k > 0
            if eltype(u) <: Union{AbstractArray, ArrayPartition}
                node_derivative!(vals[j], id, tval, k, idxs, deriv)
            else
                vals[j] = node_derivative(id, tval, k, idxs, deriv)
            end
        else
            id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
            dt = t[i] - t[i - 1]
            Θ = (tval - t[i - 1]) / dt
            idxs_internal = idxs
            if eltype(u) <: Union{AbstractArray, ArrayPartition}
                if id isa HermiteInterpolation
                    interpolant!(
                        vals[j], Θ, id, dt, u[i - 1], u[i], du[i - 1], du[i],
                        idxs_internal, deriv
                    )
                elseif id isa BasicInterpolation
                    if id.dense
                        hermite_interpolant!(
                            vals[j], Θ, dt, u[i - 1], u[i], du[i - 1], du[i],
                            idxs_internal, deriv
                        )
                    else
                        linear_interpolant!(
                            vals[j], Θ, dt, u[i - 1], u[i], idxs_internal, deriv
                        )
                    end
                else
                    interpolant!(vals[j], Θ, id, dt, u[i - 1], u[i], idxs_internal, deriv)
                end
            else
                if id isa HermiteInterpolation
                    vals[j] = interpolant(
                        Θ, id, dt, u[i - 1], u[i], du[i - 1], du[i],
                        idxs_internal, deriv
                    )
                elseif id isa BasicInterpolation
                    vals[j] = if id.dense
                        hermite_interpolant(
                            Θ, dt, u[i - 1], u[i], du[i - 1], du[i],
                            idxs_internal, deriv
                        )
                    else
                        linear_interpolant(Θ, dt, u[i - 1], u[i], idxs_internal, deriv)
                    end
                else
                    vals[j] = interpolant(Θ, id, dt, u[i - 1], u[i], idxs_internal, deriv)
                end
            end
        end
    end
    return
end

"""
$(SIGNATURES)

Get the value at tval where the solution is known at the
times t (sorted), with values u and derivatives ks
"""
@inline function interpolation(
        tval::Number, id::I, idxs, deriv::D, p,
        continuity::Symbol = :left
    ) where {I, D}
    t = id.t
    u = id.u
    (id isa HermiteInterpolation || id isa BasicInterpolation) && (du = id.du)
    tdir = sign(t[end] - t[1])
    t[end] == t[1] && tval != t[end] &&
        error("Solution interpolation cannot extrapolate from a single timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tval > tdir * t[end] &&
        error("Solution interpolation cannot extrapolate past the final timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tval < tdir * t[1] &&
        error("Solution interpolation cannot extrapolate before the first timepoint. Either start solving earlier or use the local extrapolation from the integrator interface.")
    i = scalar_searchsortedfirst(interp_search_hint(id), t, tval, tdir) # It's in the interval t[i-1] to t[i]
    i, k = interp_index(t, tval, i, deriv, continuity)
    if k > 0 && deriv == Val{0}
        if idxs === nothing
            val = u[k]
        else
            val = u[k][idxs]
        end
    elseif k > 0
        val = node_derivative(id, tval, k, idxs, deriv)
    else
        id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
        dt = t[i] - t[i - 1]
        Θ = (tval - t[i - 1]) / dt
        idxs_internal = idxs
        if id isa HermiteInterpolation
            val = interpolant(
                Θ, id, dt, u[i - 1], u[i], du[i - 1], du[i], idxs_internal,
                deriv
            )
        elseif id isa BasicInterpolation
            val = if id.dense
                hermite_interpolant(
                    Θ, dt, u[i - 1], u[i], du[i - 1], du[i], idxs_internal, deriv
                )
            else
                linear_interpolant(Θ, dt, u[i - 1], u[i], idxs_internal, deriv)
            end
        else
            val = interpolant(Θ, id, dt, u[i - 1], u[i], idxs_internal, deriv)
        end
    end
    return val
end

"""
$(SIGNATURES)

Get the value at tval where the solution is known at the
times t (sorted), with values u and derivatives ks
"""
@inline function interpolation!(
        out, tval::Number, id::I, idxs, deriv::D, p,
        continuity::Symbol = :left
    ) where {I, D}
    t = id.t
    u = id.u
    (id isa HermiteInterpolation || id isa BasicInterpolation) && (du = id.du)
    tdir = sign(t[end] - t[1])
    t[end] == t[1] && tval != t[end] &&
        error("Solution interpolation cannot extrapolate from a single timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tval > tdir * t[end] &&
        error("Solution interpolation cannot extrapolate past the final timepoint. Either solve on a longer timespan or use the local extrapolation from the integrator interface.")
    tdir * tval < tdir * t[1] &&
        error("Solution interpolation cannot extrapolate before the first timepoint. Either start solving earlier or use the local extrapolation from the integrator interface.")
    i = scalar_searchsortedfirst(interp_search_hint(id), t, tval, tdir) # It's in the interval t[i-1] to t[i]
    i, k = interp_index(t, tval, i, deriv, continuity)
    # `copyto!`, not `copy!`: the between-node kernel path has always required
    # a correctly-sized `out` (it broadcasts into it), so the exact-node
    # branches match that contract instead of silently resizing — and `copy!`'s
    # `resize!` branches are reachable allocations that would break the static
    # no-allocation guarantee of this path (`copyto!` is also alias-safe
    # without broadcast's defensive-copy machinery).
    return if k > 0 && deriv == Val{0}
        if idxs === nothing
            copyto!(out, u[k])
        else
            copyto!(out, view(u[k], idxs))
        end
    elseif k > 0
        node_derivative!(out, id, tval, k, idxs, deriv)
    else
        id.sensitivitymode && error(SENSITIVITY_INTERP_MESSAGE)
        dt = t[i] - t[i - 1]
        Θ = (tval - t[i - 1]) / dt
        idxs_internal = idxs
        if id isa HermiteInterpolation
            interpolant!(
                out, Θ, id, dt, u[i - 1], u[i], du[i - 1], du[i], idxs_internal,
                deriv
            )
        elseif id isa BasicInterpolation
            if id.dense
                hermite_interpolant!(
                    out, Θ, dt, u[i - 1], u[i], du[i - 1], du[i], idxs_internal, deriv
                )
            else
                linear_interpolant!(out, Θ, dt, u[i - 1], u[i], idxs_internal, deriv)
            end
        else
            interpolant!(out, Θ, id, dt, u[i - 1], u[i], idxs_internal, deriv)
        end
    end
end

@inline function interpolant(
        Θ, id::AbstractDiffEqInterpolation, dt, y₀, y₁, dy₀, dy₁, idxs,
        ::Type{Val{D}}
    ) where {D}
    error("$(string(typeof(id))) for $(D)th order not implemented")
end
##################### Hermite Interpolants

"""
Hairer Norsett Wanner Solving Ordinary Differential Equations I - Nonstiff Problems Page 190

Hermite Interpolation
"""
@inline function hermite_interpolant(
        Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{0}}
    )
    if idxs === nothing
        out = @. (1 - Θ) * y₀ + Θ * y₁ +
            Θ * (Θ - 1) * ((1 - 2Θ) * (y₁ - y₀) + (Θ - 1) * dt * dy₀ + Θ * dt * dy₁)
    elseif idxs isa Number
        out = (1 - Θ) * y₀[idxs] + Θ * y₁[idxs] +
            Θ * (Θ - 1) *
            (
            (1 - 2Θ) * (y₁[idxs] - y₀[idxs]) +
                (Θ - 1) * dt * dy₀[idxs] + Θ * dt * dy₁[idxs]
        )
    else
        out = similar(y₀, axes(idxs))
        @views @. out = (1 - Θ) * y₀[idxs] + Θ * y₁[idxs] +
            Θ * (Θ - 1) *
            (
            (1 - 2Θ) * (y₁[idxs] - y₀[idxs]) +
                (Θ - 1) * dt * dy₀[idxs] + Θ * dt * dy₁[idxs]
        )
    end
    return out
end

@inline function hermite_interpolant(
        Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{1}}
    )
    if idxs === nothing
        out = @. dy₀ +
            Θ * (
            -4 * dt * dy₀ - 2 * dt * dy₁ - 6 * y₀ +
                Θ * (3 * dt * dy₀ + 3 * dt * dy₁ + 6 * y₀ - 6 * y₁) + 6 * y₁
        ) / dt
    elseif idxs isa Number
        out = dy₀[idxs] +
            Θ * (
            -4 * dt * dy₀[idxs] -
                2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                3 * dt * dy₀[idxs] + 3 * dt * dy₁[idxs] +
                    6 * y₀[idxs] - 6 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / dt
    else
        out = similar(y₀, axes(idxs))
        @views @. out = dy₀[idxs] +
            Θ * (
            -4 * dt * dy₀[idxs] -
                2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                3 * dt * dy₀[idxs] + 3 * dt * dy₁[idxs] +
                    6 * y₀[idxs] - 6 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / dt
    end
    return out
end

@inline function hermite_interpolant(
        Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{2}}
    )
    if idxs === nothing
        out = @. (
            -4 * dt * dy₀ - 2 * dt * dy₁ - 6 * y₀ +
                Θ * (6 * dt * dy₀ + 6 * dt * dy₁ + 12 * y₀ - 12 * y₁) + 6 * y₁
        ) /
            (dt * dt)
    elseif idxs isa Number
        out = (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] -
                    12 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / (dt * dt)
    else
        out = similar(y₀, axes(idxs))
        @views @. out = (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] -
                    12 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / (dt * dt)
    end
    return out
end

@inline function hermite_interpolant(
        Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{3}}
    )
    if idxs === nothing
        out = @. (6 * dt * dy₀ + 6 * dt * dy₁ + 12 * y₀ - 12 * y₁) / (dt * dt * dt)
    elseif idxs isa Number
        out = (
            6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] +
                12 * y₀[idxs] - 12 * y₁[idxs]
        ) / (dt * dt * dt)
    else
        out = similar(y₀, axes(idxs))
        @views @. out = (
            6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] +
                12 * y₀[idxs] - 12 * y₁[idxs]
        ) / (dt * dt * dt)
    end
    return out
end

"""
Hairer Norsett Wanner Solving Ordinary Differential Euations I - Nonstiff Problems Page 190

Hermite Interpolation
"""
@inline function hermite_interpolant!(
        out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{0}}
    )
    if out === nothing
        return (1 - Θ) * y₀[idxs] + Θ * y₁[idxs] +
            Θ * (Θ - 1) *
            (
            (1 - 2Θ) * (y₁[idxs] - y₀[idxs]) + (Θ - 1) * dt * dy₀[idxs] +
                Θ * dt * dy₁[idxs]
        )
    elseif idxs === nothing
        @. out = (1 - Θ) * y₀ + Θ * y₁ +
            Θ * (Θ - 1) * ((1 - 2Θ) * (y₁ - y₀) + (Θ - 1) * dt * dy₀ + Θ * dt * dy₁)
    else
        @views @. out = (1 - Θ) * y₀[idxs] + Θ * y₁[idxs] +
            Θ * (Θ - 1) *
            (
            (1 - 2Θ) * (y₁[idxs] - y₀[idxs]) + (Θ - 1) * dt * dy₀[idxs] +
                Θ * dt * dy₁[idxs]
        )
    end
end

@inline function hermite_interpolant!(
        out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{1}}
    )
    if out === nothing
        return dy₀[idxs] +
            Θ * (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ *
                (3 * dt * dy₀[idxs] + 3 * dt * dy₁[idxs] + 6 * y₀[idxs] - 6 * y₁[idxs]) +
                6 * y₁[idxs]
        ) / dt
    elseif idxs === nothing
        @. out = dy₀ +
            Θ * (
            -4 * dt * dy₀ - 2 * dt * dy₁ - 6 * y₀ +
                Θ * (3 * dt * dy₀ + 3 * dt * dy₁ + 6 * y₀ - 6 * y₁) + 6 * y₁
        ) / dt
    else
        @views @. out = dy₀[idxs] +
            Θ * (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                3 * dt * dy₀[idxs] + 3 * dt * dy₁[idxs] + 6 * y₀[idxs] -
                    6 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / dt
    end
end

@inline function hermite_interpolant!(
        out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{2}}
    )
    if out === nothing
        return (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ *
                (6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] - 12 * y₁[idxs]) +
                6 * y₁[idxs]
        ) / (dt * dt)
    elseif idxs === nothing
        @. out = (
            -4 * dt * dy₀ - 2 * dt * dy₁ - 6 * y₀ +
                Θ * (6 * dt * dy₀ + 6 * dt * dy₁ + 12 * y₀ - 12 * y₁) + 6 * y₁
        ) /
            (dt * dt)
    else
        @views @. out = (
            -4 * dt * dy₀[idxs] - 2 * dt * dy₁[idxs] - 6 * y₀[idxs] +
                Θ * (
                6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] -
                    12 * y₁[idxs]
            ) + 6 * y₁[idxs]
        ) / (dt * dt)
    end
end

@inline function hermite_interpolant!(
        out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{3}}
    )
    if out === nothing
        return (6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] - 12 * y₁[idxs]) /
            (dt * dt * dt)
    elseif idxs === nothing
        @. out = (6 * dt * dy₀ + 6 * dt * dy₁ + 12 * y₀ - 12 * y₁) / (dt * dt * dt)
    else
        @views @. out = (
            6 * dt * dy₀[idxs] + 6 * dt * dy₁[idxs] + 12 * y₀[idxs] -
                12 * y₁[idxs]
        ) / (dt * dt * dt)
    end
end

@inline function hermite_interpolant(Θ, dt, y₀, y₁, dy₀, dy₁, idxs, ::Type{Val{D}}) where {D}
    error("Hermite interpolation for the $(D)th order derivative is not implemented")
end

@inline function hermite_interpolant!(
        out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs, ::Type{Val{D}}
    ) where {D}
    error("Hermite interpolation for the $(D)th order derivative is not implemented")
end

# HermiteInterpolation dispatches into the shared Hermite kernels, which
# BasicInterpolation's dense branch also calls.
@inline function interpolant(
        Θ, id::HermiteInterpolation, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{D}}
    ) where {D}
    return hermite_interpolant(Θ, dt, y₀, y₁, dy₀, dy₁, idxs, T)
end

@inline function interpolant!(
        out, Θ, id::HermiteInterpolation, dt, y₀, y₁, dy₀, dy₁, idxs,
        T::Type{Val{D}}
    ) where {D}
    return hermite_interpolant!(out, Θ, dt, y₀, y₁, dy₀, dy₁, idxs, T)
end

############################### Linear Interpolants

"""
Linear Interpolation
"""
@inline function linear_interpolant(Θ, dt, y₀, y₁, idxs, T::Type{Val{0}})
    Θm1 = (1 - Θ)
    if idxs === nothing
        out = @. Θm1 * y₀ + Θ * y₁
    elseif idxs isa Number
        out = Θm1 * y₀[idxs] + Θ * y₁[idxs]
    else
        out = similar(y₀, axes(idxs))
        @views @. out = Θm1 * y₀[idxs] + Θ * y₁[idxs]
    end
    return out
end

@inline function linear_interpolant(Θ, dt, y₀, y₁, idxs, T::Type{Val{1}})
    if idxs === nothing
        out = @. (y₁ - y₀) / dt
    elseif idxs isa Number
        out = (y₁[idxs] - y₀[idxs]) / dt
    else
        out = similar(y₀, axes(idxs))
        @views @. out = (y₁[idxs] - y₀[idxs]) / dt
    end
    return out
end

"""
Linear Interpolation
"""
@inline function linear_interpolant!(out, Θ, dt, y₀, y₁, idxs, T::Type{Val{0}})
    Θm1 = (1 - Θ)
    if out === nothing
        return Θm1 * y₀[idxs] + Θ * y₁[idxs]
    elseif idxs === nothing
        @. out = Θm1 * y₀ + Θ * y₁
    else
        @views @. out = Θm1 * y₀[idxs] + Θ * y₁[idxs]
    end
end

@inline function linear_interpolant!(out, Θ, dt, y₀, y₁, idxs, T::Type{Val{1}})
    if out === nothing
        return (y₁[idxs] - y₀[idxs]) / dt
    elseif idxs === nothing
        @. out = (y₁ - y₀) / dt
    else
        @views @. out = (y₁[idxs] - y₀[idxs]) / dt
    end
end

@inline function linear_interpolant(Θ, dt, y₀, y₁, idxs, ::Type{Val{D}}) where {D}
    error("Linear interpolation for the $(D)th order derivative is not implemented")
end

@inline function linear_interpolant!(out, Θ, dt, y₀, y₁, idxs, ::Type{Val{D}}) where {D}
    error("Linear interpolation for the $(D)th order derivative is not implemented")
end

# LinearInterpolation dispatches into the shared linear kernels, which
# BasicInterpolation's non-dense branch also calls.
@inline function interpolant(
        Θ, id::LinearInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{D}}
    ) where {D}
    return linear_interpolant(Θ, dt, y₀, y₁, idxs, T)
end

@inline function interpolant!(
        out, Θ, id::LinearInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{D}}
    ) where {D}
    return linear_interpolant!(out, Θ, dt, y₀, y₁, idxs, T)
end

############################### Constant Interpolants

"""
Constant Interpolation
"""
@inline function interpolant(
        Θ, id::ConstantInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{0}}
    )
    if idxs === nothing
        out = @. y₀
    elseif idxs isa Number
        out = y₀[idxs]
    else
        out = similar(y₀, axes(idxs))
        @views @. out = y₀[idxs]
    end
    return out
end

@inline function interpolant(
        Θ, id::ConstantInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{1}}
    )
    if idxs === nothing
        out = zeros(eltype(y₀), length(y₀))
    elseif idxs isa Number
        out = zero(eltype(y₀))
    else
        out = similar(y₀, axes(idxs))
        @views @. out = 0
    end
    return out
end

"""
Constant Interpolation
"""
@inline function interpolant!(
        out, Θ, id::ConstantInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{0}}
    )
    if out === nothing
        return y₀[idxs]
    elseif idxs === nothing
        @. out = y₀
    else
        @views @. out = y₀[idxs]
    end
end

@inline function interpolant!(
        out, Θ, id::ConstantInterpolation, dt, y₀, y₁, idxs,
        T::Type{Val{1}}
    )
    if out === nothing
        return zeros(eltype(y₀), length(idxs))
    else
        @. out = 0
    end
end

"""
    strip_interpolation(id::AbstractDiffEqInterpolation)

Return an interpolation suitable for serialization or a solution detached from
solver working state.

Solver packages may specialize this hook for interpolation types that retain a
model function, AD configuration, or other non-serializable working state. The
returned object must preserve evaluation from the saved solution data while
discarding only data that cannot be retained. The default leaves an interpolation
unchanged.

!!! warning "Developer API, not user API"
    Solution and solver implementations may extend this hook. Application code
    should serialize solutions through its normal serialization mechanism.

# Example
```julia
SciMLBase.strip_interpolation(interp::MyInterpolation) =
    MyInterpolation(interp.t, interp.u, nothing)
```
"""
strip_interpolation(id::AbstractDiffEqInterpolation) = id
strip_interpolation(id::HermiteInterpolation) = id
strip_interpolation(id::LinearInterpolation) = id
strip_interpolation(id::ConstantInterpolation) = id
strip_interpolation(id::BasicInterpolation) = id
