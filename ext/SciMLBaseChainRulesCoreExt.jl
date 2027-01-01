module SciMLBaseChainRulesCoreExt

using SciMLBase: SciMLBase, AbstractODESolution, EnsembleSolution, NonlinearProblem,
    ODESolution, RODESolution, SDEProblem, getobserved, remake, AbstractTimeseriesSolution,
    AbstractPDESolution, AbstractDifferentiableDiscretizationMetadata, pde_index_cotangent,
    pde_call_cotangent
import ChainRulesCore
import ChainRulesCore: NoTangent, AbstractZero, @non_differentiable, zero_tangent, rrule_via_ad
using SymbolicIndexingInterface: SymbolicIndexingInterface, NotSymbolic, ArraySymbolic,
    is_independent_variable, is_parameter, parameter_values, state_values, symbolic_type,
    variable_index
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
    return u.sol, Δ -> (NoTangent(), ChainRulesCore.Tangent{typeof(u)}(; sol = Δ))
end

function ChainRulesCore.rrule(
        config::ChainRulesCore.RuleConfig{>:ChainRulesCore.HasReverseMode},
        ::typeof(getindex), u::SciMLBase.SavedStateView, i::Int
    )
    pos = SciMLBase.saved_position(u.provider, i)
    y, back = _saved_index_rule(config, u.values, pos)
    function saved_state_view_getindex_pullback(Δ)
        dv = ChainRulesCore.unthunk(back(Δ)[2])
        return (NoTangent(), ChainRulesCore.Tangent{typeof(u)}(; values = dv), NoTangent())
    end
    return y, saved_state_view_getindex_pullback
end

_saved_index_rule(config, u, i) = rrule_via_ad(config, getindex, u, i)
_saved_index_rule(config, u::Number, i) = (u[i], Δ -> (NoTangent(), Δ, NoTangent()))

_is_zero_cotangent(x) = x === nothing || x isa AbstractZero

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
    if x isa ChainRulesCore.Tangent
        return ChainRulesCore.unthunk(getproperty(x, field))
    elseif x isa NamedTuple
        return haskey(x, field) ? ChainRulesCore.unthunk(getfield(x, field)) : NoTangent()
    elseif hasproperty(x, field)
        return ChainRulesCore.unthunk(getproperty(x, field))
    end
    return NoTangent()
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

function _saved_storage_cotangent(Δ, u, ss)
    Δ = ChainRulesCore.unthunk(Δ)
    _is_zero_cotangent(Δ) && return NoTangent()
    indices = SciMLBase.get_saved_state_idxs(ss)
    u isa Number && return Δ[only(indices)]
    return ChainRulesCore.ProjectTo(u)(reshape(Δ[indices], size(u)))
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
    u = VA.u[j]
    i, obs, state, p, t, ss = SciMLBase._saved_ad_context(VA, sym, j)
    if i !== nothing
        y, back = _saved_index_rule(config, u, i)
        mode = :index
    elseif obs !== nothing
        y, back = rrule_via_ad(config, obs, state, p, t)
        mode = :observed
    elseif is_independent_variable(VA, sym) || is_parameter(VA, sym)
        y = VA[sym, j]
        back = nothing
        mode = :constant
    else
        y, back = rrule_via_ad(config, getobserved(VA), sym, u, p, t)
        mode = :legacy_observed
    end
    function ODESolution_getindex_pullback(Δ)
        dsol = NoTangent()
        if mode === :index
            du_j = ChainRulesCore.unthunk(back(Δ)[2])
            dp = NoTangent()
        elseif mode === :observed
            _, du_state, dp = back(Δ)
            du_state = ChainRulesCore.unthunk(du_state)
            if ss !== nothing
                if du_state isa Union{ChainRulesCore.Tangent, NamedTuple}
                    du_vals = _field_cotangent(du_state, :values)
                    dsol = _field_cotangent(du_state, :sol)
                else
                    du_vals = du_state
                end
                du_j = _saved_storage_cotangent(du_vals, u, ss)
            else
                du_j = du_state
            end
        elseif mode === :legacy_observed
            _, _, du_j, dp, _ = back(Δ)
            du_j = ChainRulesCore.unthunk(du_j)
        else
            du_j = NoTangent()
            dp = NoTangent()
        end
        dsol_u = _field_cotangent(dsol, :u)
        dsol_prob = _field_cotangent(dsol, :prob)
        dp_sol = _unwrap_param_cotangent(_field_cotangent(dsol_prob, :p), VA.prob.p)
        du = [
            let δ = _add_cotangent(
                    k == j ? du_j : NoTangent(),
                    _is_zero_cotangent(dsol_u) ? NoTangent() : dsol_u[k]
                )
                _is_zero_cotangent(δ) ? zero(VA.u[k]) : δ
            end
                for k in eachindex(VA.u)
        ]
        dp = _add_cotangent(_unwrap_param_cotangent(dp, VA.prob.p), dp_sol)
        if _is_zero_cotangent(dp)
            dp = _unwrap_param_cotangent(zero_tangent(parameter_values(VA.prob)), VA.prob.p)
        end
        dprob = remake(VA.prob, p = dp)
        T = eltype(first(du))
        N = ndims(first(du)) + 1
        Δ′ = ODESolution{T, N}(
            du, nothing, nothing, VA.t, VA.k, nothing, dprob,
            VA.alg, VA.interp, VA.dense, 0, VA.stats, VA.alg_choice, VA.retcode,
            nothing, nothing, nothing
        )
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
