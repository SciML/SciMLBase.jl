module SciMLBaseChainRulesCoreExt

using SciMLBase: SciMLBase, AbstractODESolution, EnsembleSolution, NonlinearProblem,
    ODESolution, RODESolution, SDEProblem, AbstractTimeseriesSolution,
    AbstractPDESolution, AbstractDifferentiableDiscretizationMetadata, pde_index_cotangent,
    pde_call_cotangent
import ChainRulesCore
using ConstructionBase: ConstructionBase
import ChainRulesCore: NoTangent, AbstractZero, @non_differentiable, zero_tangent, rrule_via_ad
using SymbolicIndexingInterface: SymbolicIndexingInterface, NotSymbolic, ScalarSymbolic,
    ArraySymbolic, is_variable, parameter_values, state_values, symbolic_type, variable_index
using RecursiveArrayTools: AbstractVectorOfArray

@non_differentiable SciMLBase.checkkwargs(kwargshandle)

# numargs and isinplace use `methods()` for runtime reflection and are not differentiable.
# Mooncake already has @zero_adjoint for numargs; this is the ChainRules/Zygote equivalent.
@non_differentiable SciMLBase.numargs(::Any)
@non_differentiable SciMLBase.isinplace(::Any, ::Any)
@non_differentiable SciMLBase.isinplace(::Any, ::Any, ::Any)
@non_differentiable SciMLBase.isinplace(::Any, ::Any, ::Any, ::Any)
@non_differentiable SciMLBase.saved_slot(::Any)
@non_differentiable SciMLBase.saved_position(::Any, ::Any)

function ChainRulesCore.rrule(
        ::typeof(SymbolicIndexingInterface.symbolic_container), u::SciMLBase.SavedStateView
    )
    return u.sol, Δ -> (NoTangent(), ChainRulesCore.Tangent{typeof(u)}(; sol = _structural_solution_cotangent(u.sol, Δ)))
end

function ChainRulesCore.rrule(
        S::Type{<:SciMLBase.SavedStateView}, values, provider, sol, dims, slot
    )
    u = S(values, provider, sol, dims, slot)
    positions = provider.positions
    inverse = zeros(Int, length(values))
    for (logical, storage) in positions
        projected = provider.compact ? storage : logical
        if firstindex(inverse) <= projected <= lastindex(inverse)
            inverse[projected] = logical
        end
    end
    function saved_state_view_constructor_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        _is_zero_cotangent(Δ) && return (
            NoTangent(), NoTangent(), NoTangent(), NoTangent(), NoTangent(), NoTangent(),
        )
        if Δ isa ChainRulesCore.Tangent || Δ isa NamedTuple || hasproperty(Δ, :values)
            dvalues = _field_cotangent(Δ, :values)
            dsol = _field_cotangent(Δ, :sol)
        else
            dvalues = _array_saved_state_cotangent(Δ, values, inverse)
            dsol = NoTangent()
        end
        return (NoTangent(), dvalues, NoTangent(), dsol, NoTangent(), NoTangent())
    end
    return u, saved_state_view_constructor_pullback
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(getindex), u::SciMLBase.SavedStateView, i::Int
    )
    pos = SciMLBase.saved_position(u.provider, i)
    y, back = rrule_via_ad(config, getindex, u.values, pos)
    function saved_state_view_getindex_pullback(Δ)
        dv = ChainRulesCore.unthunk(back(Δ)[2])
        return (NoTangent(), ChainRulesCore.Tangent{typeof(u)}(; values = dv), NoTangent())
    end
    return y, saved_state_view_getindex_pullback
end

_is_zero_cotangent(x) = x === nothing || x isa AbstractZero

_is_zero_state_cotangent(x) = _is_zero_cotangent(x)
_is_zero_state_cotangent(x::Number) = iszero(x)
_is_zero_state_cotangent(x::AbstractArray{<:Number}) = all(iszero, x)
_is_zero_state_cotangent(x::Union{Tuple, NamedTuple, AbstractArray}) = all(_is_zero_state_cotangent, x)
_is_zero_state_cotangent(x::AbstractDict) = all(_is_zero_state_cotangent, values(x))
_is_zero_state_cotangent(x::ChainRulesCore.AbstractThunk) = _is_zero_state_cotangent(ChainRulesCore.unthunk(x))
function _is_zero_state_cotangent(x::ChainRulesCore.Tangent)
    return all(key -> _is_zero_state_cotangent(x[key]), keys(x))
end
function _is_zero_state_cotangent(x::ChainRulesCore.MutableTangent)
    return all(key -> _is_zero_state_cotangent(getproperty(x, key)), propertynames(x))
end

function _add_cotangent(a, b)
    a = ChainRulesCore.unthunk(a)
    b = ChainRulesCore.unthunk(b)
    _is_zero_cotangent(a) && return b
    _is_zero_cotangent(b) && return a
    return a + b
end

function _field_cotangent(x, field::Symbol)
    x = ChainRulesCore.unthunk(x)
    _is_zero_cotangent(x) && return NoTangent()
    if x isa ChainRulesCore.Tangent || x isa NamedTuple
        return hasproperty(x, field) ? ChainRulesCore.unthunk(getproperty(x, field)) : NoTangent()
    elseif hasproperty(x, field)
        return ChainRulesCore.unthunk(getproperty(x, field))
    end
    return NoTangent()
end

function _array_saved_state_cotangent(Δ, values, inverse)
    Δ = ChainRulesCore.unthunk(Δ)
    _is_zero_cotangent(Δ) && return NoTangent()
    if values isa Number
        return inverse[1] == 0 ? NoTangent() : Δ[inverse[1]]
    end
    raw = map(1:length(values)) do pos
        logical = inverse[pos]
        logical == 0 ? zero(values[pos]) : Δ[logical]
    end
    return ChainRulesCore.ProjectTo(values)(raw)
end

function _unwrap_param_cotangent(dp, p)
    dp = ChainRulesCore.unthunk(dp)
    if p isa SciMLBase.DespecializedParameters &&
            (
            dp isa ChainRulesCore.Tangent{<:SciMLBase.DespecializedParameters} ||
                (dp isa NamedTuple && haskey(dp, :params))
        )
        return ChainRulesCore.unthunk(dp.params)
    end
    return dp
end

function _retarget_cotangent(primal, Δ)
    Δ = ChainRulesCore.unthunk(Δ)
    _is_zero_cotangent(Δ) && return NoTangent()
    Δ isa ChainRulesCore.Tangent{typeof(primal)} && return Δ
    (Δ isa ChainRulesCore.Tangent || Δ isa NamedTuple) || return Δ
    names = propertynames(Δ)
    vals = map(names) do name
        val = ChainRulesCore.unthunk(getproperty(Δ, name))
        if hasproperty(primal, name)
            subprimal = getproperty(primal, name)
            if (val isa ChainRulesCore.Tangent || val isa NamedTuple) &&
                    isstructtype(typeof(subprimal)) && !(subprimal isa AbstractArray)
                val = _retarget_cotangent(subprimal, val)
            end
        end
        return val
    end
    return ChainRulesCore.Tangent{typeof(primal)}(; NamedTuple{names}(vals)...)
end

function _structural_solution_cotangent(sol, Δ)
    Δ = ChainRulesCore.unthunk(Δ)
    _is_zero_cotangent(Δ) && return NoTangent()
    (Δ isa ChainRulesCore.Tangent || Δ isa NamedTuple) && return _retarget_cotangent(sol, Δ)
    if Δ isa AbstractODESolution
        dprob = _field_cotangent(Δ, :prob)
        dp = _field_cotangent(dprob, :p)
        du0 = _field_cotangent(dprob, :u0)
        prob_tangent = if _is_zero_cotangent(dp) && _is_zero_cotangent(du0)
            NoTangent()
        elseif _is_zero_cotangent(dp)
            ChainRulesCore.Tangent{typeof(sol.prob)}(; u0 = du0)
        elseif _is_zero_cotangent(du0)
            ChainRulesCore.Tangent{typeof(sol.prob)}(; p = dp)
        else
            ChainRulesCore.Tangent{typeof(sol.prob)}(; p = dp, u0 = du0)
        end
        return ChainRulesCore.Tangent{typeof(sol)}(; u = Δ.u, prob = prob_tangent)
    elseif Δ isa AbstractArray
        du = hasproperty(Δ, :u) ? Δ.u : Δ
        return ChainRulesCore.Tangent{typeof(sol)}(; u = du)
    end
    return Δ
end

function _saved_storage_cotangent(Δ, u, ss)
    Δ = ChainRulesCore.unthunk(Δ)
    _is_zero_cotangent(Δ) && return NoTangent()
    indices = SciMLBase.get_saved_state_idxs(ss)
    isempty(indices) && return zero(u)
    u isa Number && return Δ[only(indices)]
    return ChainRulesCore.ProjectTo(u)(reshape(Δ[indices], size(u)))
end

function ChainRulesCore.rrule(
        ::typeof(SymbolicIndexingInterface.state_values),
        provider::SciMLBase.SavedObservationProvider{<:ODESolution},
        i::Union{Integer, CartesianIndex}
    )
    y = SymbolicIndexingInterface.state_values(provider, i)
    sol = provider.sol
    slot = SciMLBase._slot_index(sol, i)
    saved = sol.u[slot]
    ss = SciMLBase.get_saved_subsystem(sol)
    function saved_observation_state_values_pullback(Δ)
        dvalues = _field_cotangent(Δ, :values)
        dsol_direct = _structural_solution_cotangent(sol, _field_cotangent(Δ, :sol))
        dsol_state = NoTangent()
        if !_is_zero_cotangent(dvalues)
            dsaved = _saved_storage_cotangent(dvalues, saved, ss)
            du = map(k -> k == slot ? dsaved : zero(sol.u[k]), eachindex(sol.u))
            dsol_state = ChainRulesCore.Tangent{typeof(sol)}(; u = du)
        end
        dsol = _add_cotangent(dsol_state, dsol_direct)
        return (NoTangent(), ChainRulesCore.Tangent{typeof(provider)}(; sol = dsol), NoTangent())
    end
    return y, saved_observation_state_values_pullback
end

function ChainRulesCore.rrule(
        ::typeof(SymbolicIndexingInterface.state_values),
        sol::ODESolution,
        i::Union{Integer, CartesianIndex}
    )
    y = SymbolicIndexingInterface.state_values(sol, i)
    slot = SciMLBase._slot_index(sol, i)
    saved = sol.u[slot]
    ss = SciMLBase.get_saved_subsystem(sol)
    reconstructs = ss !== nothing && ss.state_map isa AbstractDict
    original = reconstructs ? state_values(sol.prob) : nothing
    saved_positions = reconstructs ? Set(SciMLBase.get_saved_state_idxs(ss)) : nothing
    function saved_state_values_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        dsaved = if reconstructs
            _saved_storage_cotangent(Δ, saved, ss)
        else
            Δ
        end
        du = map(k -> k == slot ? dsaved : zero(sol.u[k]), eachindex(sol.u))
        dprob = NoTangent()
        if reconstructs && original !== nothing && !_is_zero_cotangent(Δ)
            doriginal = if original isa Number
                1 in saved_positions ? zero(original) : Δ
            elseif isempty(saved_positions) && !(original isa AbstractArray)
                ChainRulesCore.ProjectTo(original)(Δ)
            else
                raw = map(eachindex(original)) do k
                    pos = LinearIndices(original)[k]
                    pos in saved_positions ? zero(original[k]) : Δ[pos]
                end
                ChainRulesCore.ProjectTo(original)(reshape(raw, size(original)))
            end
            # Reads of saved states alone keep the gradient array-shaped
            _is_zero_state_cotangent(doriginal) ||
                (dprob = ChainRulesCore.Tangent{typeof(sol.prob)}(; u0 = doriginal))
        end
        dsol = _solution_cotangent(
            sol, ChainRulesCore.Tangent{typeof(sol)}(; u = du, prob = dprob)
        )
        return (NoTangent(), dsol, NoTangent())
    end
    return y, saved_state_values_pullback
end

function _unthunk_cotangent(x)
    x = ChainRulesCore.unthunk(x)
    if x isa Array{<:Number}
        return x
    elseif x isa AbstractArray
        return map(_unthunk_cotangent, x)
    elseif x isa ChainRulesCore.StructuralTangent || x isa NamedTuple || x isa Tuple
        return map(_unthunk_cotangent, x)
    end
    return x
end

function _canonical_state_series(x, template, ntimes)
    x = ChainRulesCore.unthunk(x)
    x = x isa AbstractVectorOfArray ? x.u : x
    template = template isa AbstractVectorOfArray ? template.u : template
    if x isa AbstractArray{<:Number} && ndims(x) > 1 && size(x, ndims(x)) == ntimes &&
            template isa AbstractVector && length(template) == ntimes
        return map(eachslice(x; dims = ndims(x)), template) do slice, state
            state isa Number ? only(slice) : copy(slice)
        end
    end
    return x
end

function _solution_state_cotangent(VA, dsol)
    du_in = _field_cotangent(dsol, :u)
    if _is_zero_cotangent(du_in) && dsol isa AbstractArray && !(dsol isa AbstractODESolution)
        du_in = dsol
    end
    _is_zero_cotangent(du_in) && return map(zero, VA.u)
    du_in = _canonical_state_series(_unthunk_cotangent(du_in), VA.u, length(VA.t))
    if du_in isa AbstractVector && length(du_in) == length(VA.u)
        return map(eachindex(VA.u)) do k
            δ = du_in[k]
            _is_zero_cotangent(δ) ? zero(VA.u[k]) : δ
        end
    end
    return collect(du_in)
end

function _solution_parameter_cotangent(VA, dsol)
    dprob = _field_cotangent(dsol, :prob)
    dp = _field_cotangent(dprob, :p)
    return _unthunk_cotangent(dp)
end

function _solution_u0_cotangent(VA, dsol)
    dprob = _field_cotangent(dsol, :prob)
    du0 = _field_cotangent(dprob, :u0)
    return _unthunk_cotangent(du0)
end

function _solution_cotangent(VA, dsol)
    dsol = ChainRulesCore.unthunk(dsol)
    # The `prob` of a solution-shaped cotangent holds no derivative
    dsol isa AbstractODESolution &&
        return _state_only_cotangent(VA, _solution_state_cotangent(VA, dsol))
    dsol = _unthunk_cotangent(dsol)
    du = _solution_state_cotangent(VA, dsol)
    dp = _solution_parameter_cotangent(VA, dsol)
    du0 = _solution_u0_cotangent(VA, dsol)
    if !_is_zero_cotangent(dp) || !_is_zero_cotangent(du0)
        if _is_zero_cotangent(dp)
            dp = zero_tangent(parameter_values(VA.prob))
        end
        _is_zero_cotangent(du0) && (du0 = zero_tangent(VA.prob.u0))
        # Not a `MutableTangent`, which Zygote 0.7.11 cannot accumulate
        dprob = ChainRulesCore.Tangent{typeof(VA.prob)}(; p = dp, u0 = du0)
        return ChainRulesCore.Tangent{typeof(VA)}(; u = du, prob = dprob)
    end
    return _state_only_cotangent(VA, du)
end

function _state_only_cotangent(VA, du)
    dp = _unwrap_param_cotangent(zero_tangent(parameter_values(VA.prob)), VA.prob.p)
    du0 = zero_tangent(VA.prob.u0)
    # These are tangents, not primal problem replacements. Set them
    # structurally: `remake` validates problem data and rejects structured tangents.
    dprob = ConstructionBase.setproperties(VA.prob; p = dp, u0 = du0)
    T = eltype(first(du))
    N = ndims(first(du)) + 1
    return ODESolution{T, N}(
        du, nothing, nothing, VA.t, VA.k, nothing, dprob,
        VA.alg, VA.interp, VA.dense, 0, VA.stats, VA.alg_choice, VA.retcode,
        nothing, nothing, nothing
    )
end

# The same split as in `RecursiveArrayTools`' `getindex`: every other selector
# reads the stored sample, not the state reconstructed by `getsym`.
function _is_symbolic_selector(sym)
    return symbolic_type(sym) !== NotSymbolic() ||
        symbolic_type(eltype(sym)) !== NotSymbolic() ||
        (sym isa Union{Tuple, AbstractArray} && any(x -> symbolic_type(x) !== NotSymbolic(), sym))
end

function _storage_getindex_pullback(config, VA, sym, j)
    return function ODESolution_storage_getindex_pullback(Δ)
        saved = VA.u[j]
        dsaved = if saved isa Number
            sum(ChainRulesCore.unthunk(Δ))
        else
            ChainRulesCore.unthunk(rrule_via_ad(config, getindex, saved, sym)[2](Δ)[2])
        end
        du = map(k -> k == j ? zero(VA.u[k]) + dsaved : zero(VA.u[k]), eachindex(VA.u))
        return (NoTangent(), _state_only_cotangent(VA, du), NoTangent(), NoTangent())
    end
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{
            >:ChainRulesCore.HasReverseMode,
        },
        ::typeof(getindex),
        VA::ODESolution,
        sym,
        j::Integer
    )
    if !_is_symbolic_selector(sym)
        return VA[sym, j], _storage_getindex_pullback(config, VA, sym, j)
    elseif symbolic_type(sym) === ScalarSymbolic() && is_variable(VA, sym)
        # A saved variable reads only its storage slot, never `prob.u0`
        y = VA[sym, j] # throws for a variable that was not saved
        ss = SciMLBase.get_saved_subsystem(VA)
        idx = variable_index(VA, sym)
        if ss !== nothing && ss.state_map isa AbstractDict
            idx = ss.state_map[idx]
        end
        return y, _storage_getindex_pullback(config, VA, idx, j)
    end
    getter = SymbolicIndexingInterface.getsym(VA, sym)
    y, back = rrule_via_ad(config, getter, VA, j)
    function ODESolution_getindex_pullback(Δ)
        _, dsol, _ = back(Δ)
        Δ′ = _solution_cotangent(VA, dsol)
        return (NoTangent(), Δ′, NoTangent(), NoTangent())
    end
    return y, ODESolution_getindex_pullback
end

# `sol[i::Integer]`: under RecursiveArrayTools v4 `AbstractVectorOfArray`
# subtypes `AbstractArray`, so linear integer indexing returns the i-th
# scalar element in column-major order over the underlying state-by-time
# layout, NOT the i-th timestep vector. A dedicated rrule is still
# needed to keep dispatch from falling through to the broader
# `getindex(VA::ODESolution, sym)` rule below (which would misinterpret
# `i` as a state-variable index; #1325). The pullback scatters the
# scalar cotangent into the matching slot of `VA.u`.
function ChainRulesCore.rrule(::typeof(getindex), VA::ODESolution, i::Integer)
    inds = Tuple(CartesianIndices(size(VA))[i])
    front_inds = Base.front(inds)
    step_idx = last(inds)
    y = VA.u[step_idx][front_inds...]
    function ODESolution_scalar_pullback(Δ)
        Δ′ = map(enumerate(VA.u)) do (k, x)
            if k == step_idx
                δu = zero(x)
                δu[front_inds...] = Δ
                δu
            else
                zero(x)
            end
        end
        return (NoTangent(), Δ′, NoTangent())
    end
    return y, ODESolution_scalar_pullback
end

function ChainRulesCore.rrule(::typeof(getindex), VA::ODESolution, sym)
    return VA[sym], solution_getindex_pullback(VA, sym)
end

# Other timeseries solutions (`DAESolution`, `RODESolution`, …) only get the
# symbolic rule. Every non-symbolic index is handed to exactly the rule that
# applies without this method, so its result or error is unchanged.
function ChainRulesCore.rrule(::typeof(getindex), VA::AbstractODESolution, sym)
    if symbolic_type(sym) === NotSymbolic()
        return invoke(
            ChainRulesCore.rrule,
            Tuple{typeof(getindex), AbstractTimeseriesSolution, typeof(sym)},
            getindex, VA, sym
        )
    end
    return VA[sym], solution_getindex_pullback(VA, sym)
end

function solution_getindex_pullback(VA, sym)
    function ODESolution_getindex_pullback(Δ)
        i = symbolic_type(sym) != NotSymbolic() ? variable_index(VA, sym) : sym
        return if i === nothing
            throw(error("AD of purely-symbolic slicing for observed quantities is not yet supported. Work around this by using `A[sym,i]` to access each element sequentially in the function being differentiated."))
        elseif symbolic_type(sym) === ArraySymbolic()
            # `sol[x]` for an array symbol returns one vector per timestep.
            i = vec(i)
            Δ′ = [
                [
                    let idx = findfirst(isequal(k), i)
                        idx === nothing ? zero(x[1]) : Δ[j][idx]
                    end for k in 1:length(x)
                ]
                    for (x, j) in zip(VA.u, 1:length(VA))
            ]
            (NoTangent(), Δ′, NoTangent())
        else
            Δ′ = [
                [i == k ? Δ[j] : zero(x[1]) for k in 1:length(x)]
                    for (x, j) in zip(VA.u, 1:length(VA))
            ]
            (NoTangent(), Δ′, NoTangent())
        end
    end
    return ODESolution_getindex_pullback
end

# NOTE: Constructor rrules for ODEProblem were removed. ODEProblem is a mutable struct,
# and Zygote's mutable struct tangent cache is not reset between repeated pullback calls
# when a constructor rrule exists (the Jnew reset in Zygote src/lib/lib.jl is bypassed).
# This caused Zygote.jacobian and repeated pullback calls to accumulate gradients
# incorrectly. Without these rrules, Zygote traces through the constructor natively
# using __new__/__splatnew__ which has proper cache reset.

function ChainRulesCore.rrule(::Type{SDEProblem}, args...; kwargs...)
    function SDEProblemAdjoint(ȳ)
        return (NoTangent(), ȳ.f, ȳ.g, ȳ.u0, ȳ.tspan, ȳ.p, ȳ.kwargs, ȳ.problem_type)
    end

    return SDEProblem(args...; kwargs...), SDEProblemAdjoint
end

function ChainRulesCore.rrule(
        ::Type{
            <:ODESolution{
                T1, T2, T3, T4, T5, T6, T7, T8, T9, T10,
                T11, T12, T13, T14, T15, T16,
            },
        }, u,
        args...
    ) where {
        T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11,
        T12, T13, T14, T15, T16,
    }
    function ODESolutionAdjoint(ȳ)
        return (NoTangent(), ȳ, ntuple(_ -> NoTangent(), length(args))...)
    end

    return ODESolution{T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15, T16}(
            u, args...
        ),
        ODESolutionAdjoint
end

function ChainRulesCore.rrule(
        ::Type{
            <:RODESolution{
                T1, T2, T3, T4, T5, T6, T7, T8, T9, T10,
                T11, T12, T13, T14,
            },
        }, u,
        args...
    ) where {
        T1, T2, T3, T4, T5, T6, T7, T8, T9, T10,
        T11, T12, T13, T14,
    }
    function RODESolutionAdjoint(ȳ)
        return (NoTangent(), ȳ, ntuple(_ -> NoTangent(), length(args))...)
    end

    return RODESolution{
            T1, T2, T3, T4, T5, T6, T7, T8, T9, T10,
            T11, T12, T13, T14,
        }(u, args...),
        RODESolutionAdjoint
end

# EnsembleSolution rrule with full support for various gradient types
# Matches the Zygote extension implementation for consistency
function ChainRulesCore.rrule(
        ::Type{EnsembleSolution}, sim, time, converged, stats = nothing
    )
    out = EnsembleSolution(sim, time, converged, stats)
    function EnsembleSolution_adjoint(p̄::AbstractArray{T, N}) where {T, N}
        arrarr = [
            [
                p̄[ntuple(x -> Colon(), Val(N - 2))..., j, i]
                    for j in 1:size(p̄)[end - 1]
            ] for i in 1:size(p̄)[end]
        ]
        return (
            NoTangent(),
            EnsembleSolution(arrarr, 0.0, true, stats),
            NoTangent(),
            NoTangent(),
            NoTangent(),
        )
    end
    function EnsembleSolution_adjoint(p̄::AbstractArray{<:AbstractArray, 1})
        return (
            NoTangent(),
            EnsembleSolution(p̄, 0.0, true, stats),
            NoTangent(),
            NoTangent(),
            NoTangent(),
        )
    end
    function EnsembleSolution_adjoint(p̄::AbstractVectorOfArray)
        return (
            NoTangent(),
            EnsembleSolution(p̄, 0.0, true, stats),
            NoTangent(),
            NoTangent(),
            NoTangent(),
        )
    end
    function EnsembleSolution_adjoint(p̄::EnsembleSolution)
        return (NoTangent(), p̄, NoTangent(), NoTangent(), NoTangent())
    end
    function EnsembleSolution_adjoint(p̄::NamedTuple)
        return (NoTangent(), p̄.u, NoTangent(), NoTangent(), NoTangent())
    end
    return out, EnsembleSolution_adjoint
end

function ChainRulesCore.rrule(
        ::Type{SciMLBase.IntervalNonlinearProblem}, args...; kwargs...
    )
    function IntervalNonlinearProblemAdjoint(ȳ)
        return (NoTangent(), ȳ.f, ȳ.tspan, ȳ.p, ȳ.kwargs, ȳ.problem_type)
    end

    return SciMLBase.IntervalNonlinearProblem(args...; kwargs...), IntervalNonlinearProblemAdjoint
end

# This is a workaround for the fact `NonlinearProblem` is a mutable struct. In SciMLSensitivity, we call
# `back` explicitly while already in a reverse pass causing a nested gradient call. The mutable struct
# causes accumulation anytime `getfield/property` is called, accumulating multiple times. This tries to treat
# AbstractDEProblem as immutable for the purposes of reverse mode AD.
#
# The cotangent must be a `Tangent` (not a single-field `NamedTuple`): Zygote canonicalizes
# `Tangent`s to full-width NamedTuples over all struct fields, whereas a partial NamedTuple
# like `(p = dp,)` cannot be `Zygote.accum`ed with cotangents for the same problem coming
# from other pullbacks (which are full-width), throwing
# `ArgumentError: ... keys must be a subset of ... keys`.
function ChainRulesCore.rrule(
        ::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(Base.getproperty), x::NonlinearProblem, f::Symbol
    )
    val = getfield(x, f)
    function back(der)
        dx = if der === nothing || der isa ChainRulesCore.AbstractZero
            ChainRulesCore.ZeroTangent()
        else
            ChainRulesCore.Tangent{typeof(x)}(; NamedTuple{(f,)}((der,))...)
        end
        return (ChainRulesCore.NoTangent(), dx, ChainRulesCore.NoTangent())
    end
    return val, back
end

# PDE solution wrappers. A discretizer builds the wrapper from the solver's solution inside
# `solve`, and the wrapper is indexed and evaluated by symbols, through code that reverse
# mode cannot trace in general. For metadata that subtypes
# `AbstractDifferentiableDiscretizationMetadata` the rules below route every cotangent back
# to `original_sol`, whose rules the solver packages provide; the map from a field or an
# evaluation back to the solver's solution is the discretizer's, through
# `pde_index_cotangent` and `pde_call_cotangent`. Other metadata gets no rule here.

# The cotangent of `A.original_sol` that a hook describes, with the observed terms pulled
# back through the AD system in use. Their parameter part goes in `prob.p`, where the
# solver's rules look for the parameter cotangent of an observed value.
function _original_sol_cotangent(config, A, c)
    c === nothing && return NoTangent()
    sol = A.original_sol
    hastime = sol isa AbstractTimeseriesSolution
    c.u === nothing && isempty(c.observed) && return NoTangent()
    Δu = if c.u === nothing
        hastime ? [zero(u) for u in sol.u] : zero(sol.u)
    else
        hastime ? copy(c.u) : c.u
    end
    p = parameter_values(sol)
    Δp = NoTangent()
    for term in c.observed
        if hastime
            f, k, δ = term
            _, du, dp, _ = rrule_via_ad(config, f, sol.u[k], p, sol.t[k])[2](δ)
            du = ChainRulesCore.unthunk(du)
            du isa AbstractZero || (Δu[k] = Δu[k] + du)
        else
            f, δ = term
            _, du, dp = rrule_via_ad(config, f, sol.u, p)[2](δ)
            du = ChainRulesCore.unthunk(du)
            du isa AbstractZero || (Δu = Δu + du)
        end
        Δp = Δp + ChainRulesCore.unthunk(dp)
    end
    Δprob = Δp isa AbstractZero ? NoTangent() : ChainRulesCore.Tangent{typeof(sol.prob)}(; p = Δp)
    return ChainRulesCore.Tangent{typeof(sol)}(; u = Δu, prob = Δprob)
end

function _wrapper_cotangent(A, Δsol)
    Δsol isa AbstractZero && return NoTangent()
    return ChainRulesCore.Tangent{typeof(A)}(; original_sol = Δsol)
end

# The constructor `wrap_sol` calls. Only `original_sol` carries a gradient back; `u`, `interp`
# and `prob` are reached through the rules below, so a cotangent on them means a path that
# has no rule, and it is an error rather than a zero. The other fields, the saved times, the
# grids and the metadata, are constants of the wrapping. Wrapping a wrapper is the identity.
for W in (:PDETimeSeriesSolution, :PDENoTimeSolution)
    @eval function ChainRulesCore.rrule(
            ::Type{SciMLBase.$W}, sol, metadata::AbstractDifferentiableDiscretizationMetadata
        )
        A = SciMLBase.$W(sol, metadata)
        function wrapper_pullback(ȳ)
            ȳ = ChainRulesCore.unthunk(ȳ)
            ȳ isa AbstractZero && return (NoTangent(), NoTangent(), NoTangent())
            A === sol && return (NoTangent(), ȳ, NoTangent())
            for field in (:u, :interp, :prob)
                getproperty(ȳ, field) isa AbstractZero || throw(
                    ArgumentError(
                        "Reverse-mode differentiation reaches a PDE solution through `sol[sym]` and `sol(args...)`; the `$field` field of the solution has no rule."
                    )
                )
            end
            return (NoTangent(), ȳ.original_sol, NoTangent())
        end
        return A, wrapper_pullback
    end
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(getindex), A::AbstractPDESolution{T, N, S, D}, sym
    ) where {T, N, S, D <: AbstractDifferentiableDiscretizationMetadata}
    y = A[sym]
    function pde_getindex_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa AbstractZero && return (NoTangent(), NoTangent(), NoTangent())
        Δsol = _original_sol_cotangent(config, A, pde_index_cotangent(A, sym, Δ))
        return (NoTangent(), _wrapper_cotangent(A, Δsol), NoTangent())
    end
    return y, pde_getindex_pullback
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(getindex), A::AbstractPDESolution{T, N, S, D}, sym, ind, inds...
    ) where {T, N, S, D <: AbstractDifferentiableDiscretizationMetadata}
    # `sol[sym, inds...]` is `sol[sym][inds...]` in the interface, so the cotangent of the slice
    # is scattered into a cotangent of the field.
    y = A[sym, ind, inds...]
    Δinds = ntuple(_ -> NoTangent(), length(inds) + 1)
    function pde_getindex_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa AbstractZero && return (NoTangent(), NoTangent(), NoTangent(), Δinds...)
        Δfield = fill!(similar(A[sym]), 0)
        view(Δfield, ind, inds...) .+= Δ  # accumulates over a repeated index
        Δsol = _original_sol_cotangent(config, A, pde_index_cotangent(A, sym, Δfield))
        return (NoTangent(), _wrapper_cotangent(A, Δsol), NoTangent(), Δinds...)
    end
    return y, pde_getindex_pullback
end

# The evaluation `sol(args...; dv)` of the documented interface: numbers, arrays and colons,
# with the dependent variable as the only keyword. The keywords go to the evaluation as
# given, so that the discretizer's default for `dv` stays in force; the hook gets `nothing`
# then.
function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        A::AbstractPDESolution{T, N, S, D}, args::Vararg{Union{Number, AbstractArray, Colon}};
        kwargs...
    ) where {T, N, S, D <: AbstractDifferentiableDiscretizationMetadata}
    issubset(keys(kwargs), (:dv,)) || throw(
        ArgumentError(
            "Reverse-mode differentiation of `sol(args...; kwargs...)` covers the `dv` keyword only, got $(keys(kwargs))."
        )
    )
    y = A(args...; kwargs...)
    dv = get(kwargs, :dv, nothing)
    function pde_call_pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        Δ isa AbstractZero && return (NoTangent(), ntuple(_ -> NoTangent(), length(args))...)
        c, Δargs = pde_call_cotangent(A, args, dv, Δ)
        Δsol = _original_sol_cotangent(config, A, c)
        return (_wrapper_cotangent(A, Δsol), map(a -> something(a, NoTangent()), Tuple(Δargs))...)
    end
    return y, pde_call_pullback
end

# Match arguments that fit the stored field types so AD can differentiate converting calls.
function ChainRulesCore.rrule(
        S::Type{SciMLBase.NonlinearSolution{T, N, U, R, P, A, O, B, ST, Tr, RC}},
        u::U, resid::R, prob::P, alg::A, retcode::RC, original::O,
        left::B, right::B, stats::ST, trace::Tr
    ) where {T, N, U, R, P, A, O, B, ST, Tr, RC}
    sol = S(u, resid, prob, alg, retcode, original, left, right, stats, trace)
    function NonlinearSolutionAdjoint(ȳ)
        ȳ = ChainRulesCore.unthunk(ȳ)
        if ȳ isa Union{ChainRulesCore.Tangent, AbstractZero}
            return (
                NoTangent(), ȳ.u, ȳ.resid, ȳ.prob, ȳ.alg, NoTangent(),
                ȳ.original, ȳ.left, ȳ.right, ȳ.stats, ȳ.trace,
            )
        end
        # The indexing adjoint can carry state cotangents in a solution with primal metadata.
        du = ȳ isa SciMLBase.AbstractNonlinearSolution ? state_values(ȳ) : ȳ
        return (NoTangent(), du, ntuple(_ -> NoTangent(), 9)...)
    end
    return sol, NonlinearSolutionAdjoint
end

end
