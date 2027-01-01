module SciMLBaseChainRulesCoreExt

using SciMLBase: SciMLBase, AbstractODESolution, EnsembleSolution, NonlinearProblem,
    ODESolution, RODESolution, SDEProblem, getobserved, remake, AbstractTimeseriesSolution,
    AbstractPDESolution, AbstractDifferentiableDiscretizationMetadata, pde_index_cotangent,
    pde_call_cotangent
import ChainRulesCore
import ChainRulesCore: NoTangent, AbstractZero, @non_differentiable, zero_tangent, rrule_via_ad
using SymbolicIndexingInterface: SymbolicIndexingInterface, NotSymbolic, ArraySymbolic,
    parameter_values, state_values, symbolic_type, variable_index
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
@non_differentiable SymbolicIndexingInterface.symbolic_container(::SciMLBase.SavedStateView)

function _saved_unit_cotangent(values::AbstractArray, pos::Int, Δ)
    if ismutable(values)
        v = zero(values)
        v[pos] = Δ
        return v
    end
    buf = zeros(promote_type(eltype(values), typeof(Δ)), size(values))
    buf[pos] = Δ
    return ChainRulesCore.ProjectTo(values)(buf)
end
_saved_unit_cotangent(::Number, ::Int, Δ) = Δ

function _project_cotangent_to_saved(values::Number, provider, Δu)
    k = only(keys(provider.positions))
    return Δu[k]
end

function _project_cotangent_to_saved(values::AbstractArray, provider, Δu)
    buf = zeros(promote_type(eltype(values), eltype(Δu)), size(values))
    for (orig_idx, saved_pos) in provider.positions
        pos = provider.compact ? saved_pos : orig_idx
        buf[pos] += Δu[orig_idx]
    end
    return ChainRulesCore.ProjectTo(values)(buf)
end

function ChainRulesCore.rrule(::typeof(getindex), u::SciMLBase.SavedStateView, i::Int)
    pos = SciMLBase.saved_position(u.provider, i)
    y = u.values[pos]
    function saved_state_view_getindex_pullback(Δ)
        Δu = ChainRulesCore.unthunk(Δ)
        dvalues = Δu isa AbstractZero ? ChainRulesCore.ZeroTangent() :
            _saved_unit_cotangent(u.values, pos, Δu)
        du = ChainRulesCore.Tangent{typeof(u)}(; values = dvalues)
        return (NoTangent(), du, NoTangent())
    end
    return y, saved_state_view_getindex_pullback
end

function ChainRulesCore.rrule(
        ::typeof(SciMLBase._saved_ad_state), provider, u, slot::Int, sol, is_sc_expr::Bool
    )
    y = SciMLBase._saved_ad_state(provider, u, slot, sol, is_sc_expr)
    function saved_ad_state_pullback(Δ)
        Δu = ChainRulesCore.unthunk(Δ)
        δu = if Δu isa AbstractZero
            ChainRulesCore.ZeroTangent()
        elseif y isa SciMLBase.SavedStateView && Δu isa ChainRulesCore.Tangent
            hasproperty(Δu, :values) ? ChainRulesCore.unthunk(Δu.values) :
                ChainRulesCore.ZeroTangent()
        else
            _project_cotangent_to_saved(u, provider, Δu)
        end
        return (NoTangent(), NoTangent(), δu, NoTangent(), NoTangent(), NoTangent())
    end
    return y, saved_ad_state_pullback
end

function _eval_saved_ad_observed(obsfn, provider, u, p, t, slot, sol, is_sc_expr)
    return obsfn(SciMLBase._saved_ad_state(provider, u, slot, sol, is_sc_expr), p, t)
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
    function ODESolution_getindex_pullback(Δ)
        ctx = SciMLBase._saved_ad_context(VA, sym, j)
        du,
            dp = if ctx !== nothing
            if ctx.is_observed
                grz = rrule_via_ad(
                    config, _eval_saved_ad_observed, ctx.obsfn, ctx.provider,
                    VA.u[j], VA.prob.p, VA.t[j], ctx.slot, VA, ctx.is_sc_expr
                )[2](Δ)
                du_j = ChainRulesCore.unthunk(grz[4])
                if du_j isa AbstractZero
                    du_j = zero(VA.u[j])
                end
                du = [k == j ? du_j : zero(VA.u[1]) for k in 1:length(VA.u)]
                dp = ChainRulesCore.unthunk(grz[5])
                if dp isa AbstractZero
                    dp = zero_tangent(parameter_values(VA.prob))
                end
                du, dp
            else
                i = ctx.index
                du = if VA.u[1] isa Number
                    [
                        m == j ? (i == 1 ? Δ : zero(VA.u[1])) : zero(VA.u[1])
                            for m in 1:length(VA.u)
                    ]
                else
                    [
                        m == j ? _saved_unit_cotangent(VA.u[j], i, Δ) : zero(VA.u[1])
                            for m in 1:length(VA.u)
                    ]
                end
                du, zero_tangent(VA.prob.p)
            end
        else
            i = symbolic_type(sym) != NotSymbolic() ? variable_index(VA, sym) : sym
            if i === nothing
                getter = getobserved(VA)
                grz = rrule_via_ad(config, getter, sym, VA.u[j], VA.prob.p, VA.t[j])[2](Δ)
                du = [k == j ? grz[3] : zero(VA.u[1]) for k in 1:length(VA.u)]
                dp = grz[4] # pullback for p
                if dp == NoTangent()
                    dp = zero_tangent(parameter_values(VA.prob))
                end
                du, dp
            else
                du = [
                    m == j ? [i == k ? Δ : zero(VA.u[1][1]) for k in 1:length(VA.u[1])] :
                        zero(VA.u[1]) for m in 1:length(VA.u)
                ]
                du, zero_tangent(VA.prob.p)
            end
        end
        # `remake` cannot consume a `Tangent` over the despecialized container, so
        # reduce the cotangent to the wrapped parameter object first.
        if dp isa ChainRulesCore.Tangent{<:SciMLBase.DespecializedParameters}
            dp = dp.params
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
    return VA[sym, j], ODESolution_getindex_pullback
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
