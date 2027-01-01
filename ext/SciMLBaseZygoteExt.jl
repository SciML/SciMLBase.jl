module SciMLBaseZygoteExt

using Zygote: Zygote, pullback
using ZygoteRules: ZygoteRules, @adjoint, literal_getfield, literal_getproperty
import ChainRulesCore
using ConstructionBase: ConstructionBase
using FillArrays: Fill
using SciMLBase: SciMLBase, ODESolution, remake, ODEFunction,
    build_solution, EnsembleSolution, NonlinearSolution, SDEProblem
using SymbolicIndexingInterface: symbolic_type, NotSymbolic, ArraySymbolic, variable_index,
    is_observed, observed, parameter_values, state_values, current_time
using RecursiveArrayTools: RecursiveArrayTools, recursivecopy, recursivefill!

# Reverse-mode cotangents for an `ODESolution` arrive in two representations.
# Rules written against the solve contract use the solution (or its backing
# state array) as an array-shaped state cotangent, while field access and
# observed-function rules use structural tangents that can also carry `prob.p`.
# Zygote otherwise accumulates two array-shaped solutions by broadcasting them,
# discarding the parameter part, and has no addition for array/structural
# mixtures. These helpers merge those representations back into the established
# array-shaped solution cotangent while preserving its explicit parameter part.
_is_zero_cotangent(x) = x === nothing || x isa ChainRulesCore.AbstractZero

function _accum_cotangent(a, b)
    _is_zero_cotangent(a) && return b
    _is_zero_cotangent(b) && return a
    return Zygote.accum(a, b)
end

function _state_series_cotangent(x, template)
    x = x isa RecursiveArrayTools.AbstractVectorOfArray ? x.u : x
    if x isa AbstractMatrix && template isa AbstractVector &&
            size(x, 2) == length(template)
        return [copy(col) for col in eachcol(x)]
    end
    return x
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

function _materialize_state_series(x, template)
    x = ChainRulesCore.unthunk(x)
    x = _state_series_cotangent(x, template)
    if x isa AbstractVector && template isa AbstractVector && length(x) == length(template)
        return map(eachindex(template)) do k
            δ = x[k]
            _is_zero_cotangent(δ) ? zero(template[k]) : δ
        end
    end
    return x
end

function _solution_cotangent_container(
        template, u, p, u0 = ChainRulesCore.zero_tangent(template.prob.u0)
    )
    p = _unwrap_param_cotangent(p, template.prob.p)
    u = _materialize_state_series(u, template.u)
    T = eltype(first(u))
    N = ndims(first(u)) + 1
    # These are tangents, not primal problem replacements. Set them structurally:
    # `remake` validates problem data and rejects structured tangents.
    return ODESolution{T, N}(
        u, nothing, nothing, template.t, template.k, nothing,
        ConstructionBase.setproperties(template.prob; p = p, u0 = u0), template.alg,
        template.interp, template.dense, 0, template.stats, template.alg_choice,
        template.retcode, nothing, nothing, nothing
    )
end

function _merge_solution_cotangents(x::ODESolution, y::ODESolution)
    u = Zygote.accum(
        _state_series_cotangent(x.u, x.u),
        _state_series_cotangent(y.u, y.u)
    )
    p = _accum_cotangent(x.prob.p, y.prob.p)
    u0 = _accum_cotangent(x.prob.u0, y.prob.u0)
    return _solution_cotangent_container(x, u, p, u0)
end

function _merge_array_solution_cotangent(a, sol::ODESolution)
    u = Zygote.accum(
        _state_series_cotangent(a, sol.u),
        _state_series_cotangent(sol.u, sol.u)
    )
    return _solution_cotangent_container(sol, u, sol.prob.p, sol.prob.u0)
end

function _cotangent_field(x, f::Symbol)
    x = ChainRulesCore.unthunk(x)
    _is_zero_cotangent(x) && return nothing
    x isa NamedTuple && return haskey(x, f) ? getfield(x, f) : nothing
    return hasproperty(x, f) ? getproperty(x, f) : nothing
end

function _merge_structural_solution_cotangent(x, sol::ODESolution)
    du = _cotangent_field(x, :u)
    du = _is_zero_cotangent(du) ? map(zero, sol.u) :
        _state_series_cotangent(du, sol.u)
    u = Zygote.accum(du, _state_series_cotangent(sol.u, sol.u))
    dprob = _cotangent_field(x, :prob)
    dp = _accum_cotangent(_cotangent_field(dprob, :p), sol.prob.p)
    du0 = _accum_cotangent(_cotangent_field(dprob, :u0), sol.prob.u0)
    return _solution_cotangent_container(sol, u, dp, du0)
end

Zygote.accum(x::ODESolution, y::ODESolution) = _merge_solution_cotangents(x, y)

function _merge_array_indexing_cotangents(x::ODESolution, y::AbstractArray, zs::AbstractArray...)
    acc = y isa ODESolution ? _merge_solution_cotangents(x, y) :
        _merge_array_solution_cotangent(y, x)
    for z in zs
        acc = z isa ODESolution ? _merge_solution_cotangents(acc, z) :
            _merge_array_solution_cotangent(z, acc)
    end
    return acc
end

Zygote.accum(x::ODESolution, y::ODESolution, zs::AbstractArray...) =
    _merge_array_indexing_cotangents(x, y, zs...)
Zygote.accum(x::ODESolution, y::AbstractArray, zs::AbstractArray...) =
    _merge_array_indexing_cotangents(x, y, zs...)
Zygote.accum(x::AbstractArray, y::ODESolution, zs::AbstractArray...) =
    _merge_array_indexing_cotangents(y, x, zs...)
Zygote.accum(x::AbstractArray, y::ODESolution) =
    _merge_array_solution_cotangent(x, y)
Zygote.accum(x::ODESolution, y::AbstractArray) =
    _merge_array_solution_cotangent(y, x)
Zygote.accum(x::NamedTuple, y::ODESolution) =
    _merge_structural_solution_cotangent(x, y)
Zygote.accum(x::ODESolution, y::NamedTuple) =
    _merge_structural_solution_cotangent(y, x)
Zygote.accum(x::ChainRulesCore.Tangent, y::ODESolution) =
    _merge_structural_solution_cotangent(x, y)
Zygote.accum(x::ODESolution, y::ChainRulesCore.Tangent) =
    _merge_structural_solution_cotangent(y, x)

# SciML problem types are mutable structs, so Zygote routes their field-access
# cotangents through the per-`Context` mutable-struct accumulator (`grad_mut`),
# keyed on the problem instance. That accumulator is shared across all pullback
# invocations of one context, so when several independent pullbacks read fields
# of the *same* problem (one per trajectory in the ensemble `tmap`/
# `responsible_map` adjoints below) and their structural tangents are then
# `accum`ed, each tangent carries a snapshot of the *running* accumulator and the
# earlier trajectories' contributions are double-counted. (Zygote's Ref-identity
# protocol that normally prevents this is broken as soon as the cotangent is
# materialized at a ChainRules boundary, which the per-trajectory solve rrules
# guarantee.) Treat problems as immutable for reverse-mode AD instead, mirroring
# the `getproperty(::NonlinearProblem)` rrule in SciMLBaseChainRulesCoreExt.
# Scoped to `AbstractDEProblem` so that `AbstractNonlinearProblem` keeps its
# existing behavior — its nested-AD path already produces partial-`NamedTuple`
# problem cotangents (the `getproperty` rrule in the ChainRulesCore ext), which
# this full-`NamedTuple` pullback would collide with in `Zygote.accum`.
@adjoint function literal_getfield(
        prob::SciMLBase.AbstractDEProblem, ::Val{f}
    ) where {f}
    val = getfield(prob, f)
    function problem_literal_getfield_pullback(Δ)
        Zygote.accum_param(__context__, val, Δ) === nothing && return (nothing, nothing)
        name = f isa Integer ? fieldname(typeof(prob), f) : f
        ((; Zygote.nt_nothing(prob)..., name => Δ), nothing)
    end
    val, problem_literal_getfield_pullback
end

@adjoint function SciMLBase.remake(prob::ODEFunction; kw...)
    y = remake(prob; kw...)
    function odefunction_remake_back(Δ)
        (Δ,)
    end
    y, odefunction_remake_back
end

@adjoint function literal_getproperty(sol::ODESolution, ::Val{:u})
    function ode_solution_u_adjoint(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        u = getfield(sol, :u)
        du = _is_zero_cotangent(Δ) ? map(zero, u) : _state_series_cotangent(Δ, u)
        dp = ChainRulesCore.zero_tangent(parameter_values(sol))
        return (_solution_cotangent_container(sol, du, dp),)
    end
    return getfield(sol, :u), ode_solution_u_adjoint
end

@adjoint function Base.getindex(VA::ODESolution, sym, j::Integer)
    res, pullback = ChainRulesCore.rrule(Zygote.ZygoteRuleConfig(), getindex, VA, sym, j)
    return res, Base.tail ∘ pullback
end

# `sol[:, j::Integer]` selects the whole state at timestep `j` (i.e. `VA.u[j]`).
# Under RecursiveArrayTools v4 this getindex has no VectorOfArray-specific
# adjoint, so it would fall through to ChainRules' generic `∇getindex`, whose
# cotangent the solve reverse pass reads as zero — making `Zygote.gradient` of,
# e.g., `sum(sol[:, end])` come back all zeros. Scatter `Δ` into the `j`-th slot
# of a per-timestep cotangent, matching the `sol[i::Integer]` rule below. The
# `::Colon` method is more specific than the `sym` method above, so `sol[:, j]`
# dispatches here.
@adjoint function Base.getindex(VA::ODESolution, ::Colon, j::Integer)
    function ODESolution_colon_getindex_pullback(Δ)
        Δ′ = map(enumerate(VA.u)) do (k, x)
            if k == j
                δu = zero(x)
                copyto!(δu, Δ)
                δu
            else
                Fill(zero(eltype(x)), size(x))
            end
        end
        return (Δ′, nothing, nothing)
    end
    return VA[:, j], ODESolution_colon_getindex_pullback
end

@adjoint function EnsembleSolution(sim, time, converged, stats)
    out = EnsembleSolution(sim, time, converged, stats)
    function EnsembleSolution_adjoint(p̄::AbstractArray{T, N}) where {T, N}
        arrarr = [
            [
                p̄[ntuple(x -> Colon(), Val(N - 2))..., j, i]
                    for j in 1:size(p̄)[end - 1]
            ] for i in 1:size(p̄)[end]
        ]
        (EnsembleSolution(arrarr, 0.0, true, stats), nothing, nothing, nothing)
    end
    function EnsembleSolution_adjoint(p̄::AbstractArray{<:AbstractArray, 1})
        (EnsembleSolution(p̄, 0.0, true, stats), nothing, nothing, nothing)
    end
    function EnsembleSolution_adjoint(p̄::RecursiveArrayTools.AbstractVectorOfArray)
        (EnsembleSolution(p̄, 0.0, true, stats), nothing, nothing, nothing)
    end
    function EnsembleSolution_adjoint(p̄::EnsembleSolution)
        (p̄, nothing, nothing, nothing)
    end
    function EnsembleSolution_adjoint(p̄::NamedTuple)
        (p̄.u, nothing, nothing, nothing)
    end
    out, EnsembleSolution_adjoint
end

# `sol[i::Integer]` / `sol[I::CartesianIndex]`: under RecursiveArrayTools v4
# `AbstractVectorOfArray` subtypes `AbstractArray`, so scalar indexing returns
# the corresponding scalar element over the underlying state-by-time layout,
# NOT the i-th timestep vector. Linear `i` maps through
# `CartesianIndices(size(VA))[i]`; a `CartesianIndex` already is that tuple
# (e.g. from `eachindex(VA)`, which is `IndexCartesian`). A dedicated adjoint is
# needed in both cases to keep dispatch from falling through to the broader
# `Base.getindex(VA::ODESolution, sym)` rule below (which would misinterpret the
# index as a state-variable symbol; #1325). The pullback scatters the scalar
# cotangent into the matching slot of `VA.u`.
@adjoint function Base.getindex(VA::ODESolution, i::Union{Integer, CartesianIndex})
    inds = i isa CartesianIndex ? Tuple(i) : Tuple(CartesianIndices(size(VA))[i])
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
                Fill(zero(eltype(x)), size(x))
            end
        end
        return (Δ′, nothing)
    end
    return y, ODESolution_scalar_pullback
end

@adjoint function Base.getindex(VA::ODESolution, sym)
    function ODESolution_getindex_pullback(Δ)
        i = symbolic_type(sym) != NotSymbolic() ? variable_index(VA, sym) : sym
        if is_observed(VA, sym)
            f = observed(VA, sym)
            p = parameter_values(VA)
            u = state_values(VA)
            t = current_time(VA)
            y, back = Zygote.pullback(u, p) do u, p
                f.(u, Ref(p), t)
            end
            gs = back(Δ)
            (u = gs[1], prob = (p = gs[2],)), nothing
        elseif i === nothing
            throw(error("Zygote AD of purely-symbolic slicing for observed quantities is not yet supported. Work around this by using `A[sym,i]` to access each element sequentially in the function being differentiated."))
        else
            VA = recursivecopy(VA)
            recursivefill!(VA, zero(eltype(VA)))
            v = view(VA, i, ntuple(_ -> :, ndims(VA) - 1)...)
            copyto!(v, Δ)
            # Array-only cotangent producers otherwise retain the primal
            # parameters in `prob.p`. Make the absent parameter contribution
            # explicit so accumulation with structural parameter tangents does
            # not mistake the primal values for a cotangent.
            VA = _solution_cotangent_container(
                VA, VA.u, ChainRulesCore.zero_tangent(parameter_values(VA))
            )
            (VA, nothing)
        end
    end
    VA[sym], ODESolution_getindex_pullback
end

function obs_grads(VA, sym, obs_idx, Δ)
    y, back = Zygote.pullback(VA) do sol
        getindex.(Ref(sol), sym[obs_idx])
    end
    Δreduced = reduce(hcat, Δ)
    Δobs = eachrow(Δreduced[obs_idx, :])
    return back(Δobs)
end

function obs_grads(VA, sym, ::Nothing, Δ)
    return Zygote.nt_nothing(VA)
end

# Index the `getindex` cotangent `Δ` for the `idx`-th selected variable at
# timestep `t_idx`. `sol[syms]` produces a per-timestep vector-of-vectors
# cotangent indexed as `Δ[t_idx][idx]`, whereas `sol[syms, :]` produces a
# `length(syms) × ntime` matrix cotangent indexed as `Δ[idx, t_idx]`. An
# `AbstractVectorOfArray` cotangent (column = timestep) satisfies the matrix
# convention, so both reverse rules share this helper.
_getindex_cotangent(Δ::AbstractMatrix, idx, t_idx) = Δ[idx, t_idx]
_getindex_cotangent(Δ, idx, t_idx) = Δ[t_idx][idx]

function not_obs_grads(VA::ODESolution{T}, sym, not_obss_idx, i, Δ) where {T}
    Δ′ = map(enumerate(VA.u)) do (t_idx, us)
        map(enumerate(us)) do (u_idx, u)
            if u_idx in i
                idx = findfirst(isequal(u_idx), i)
                _getindex_cotangent(Δ, idx, t_idx)
            else
                zero(T)
            end
        end
    end

    return Δ′
end

# Shared reverse-pass body for `sol[syms]` and `sol[syms, :]`: map the
# selection cotangent `Δ` back onto a structural cotangent for `VA` (its `u`
# field plus observed-variable contributions). `Δ` may be a per-timestep
# vector-of-vectors (`sol[syms]`) or a `length(syms) × ntime` matrix
# (`sol[syms, :]`); `not_obs_grads`/`_getindex_cotangent` handle both.
function odesolution_getindex_cotangent(VA, sym, Δ)
    # An array symbol (e.g. `x` for `@variables x(t)[1:2]`) is scattered as its
    # scalar components.
    sym = sym isa Tuple || symbolic_type(sym) === ArraySymbolic() ? vec(collect(sym)) : sym
    i = map(x -> symbolic_type(x) != NotSymbolic() ? variable_index(VA, x) : x, sym)
    # Timesteps the loss never reads (e.g. `sol[syms][end]`) arrive as `nothing`.
    if !(Δ isa AbstractMatrix) && any(isnothing, Δ)
        Δ = map(δ -> δ === nothing ? zeros(eltype(VA), length(sym)) : δ, Δ)
    end

    obs_idx = findall(s -> is_observed(VA, s), sym)
    not_obs_idx = setdiff(1:length(sym), obs_idx)

    gs_obs = obs_grads(VA, sym, isempty(obs_idx) ? nothing : obs_idx, Δ)
    gs_not_obs = not_obs_grads(VA, sym, not_obs_idx, i, Δ)

    return Zygote.accum(gs_obs[1], (u = gs_not_obs,))
end

@adjoint function Base.getindex(
        VA::ODESolution{T}, sym::Union{Tuple, AbstractVector}
    ) where {T}
    function ODESolution_getindex_pullback(Δ)
        (odesolution_getindex_cotangent(VA, sym, Δ), nothing)
    end
    VA[sym], ODESolution_getindex_pullback
end

# `sol[syms, :]` selects the chosen variables across every timestep. The 3-arg
# form does not hit the rule above and would otherwise fall through to
# ChainRules' generic `∇getindex`, which cannot build a zero cotangent for the
# `AbstractVectorOfArray`-backed solution under RecursiveArrayTools v4. Its
# primal is the `length(syms) × ntime` matrix `VA[sym, :]` (not the 2-arg
# `VA[sym]`, which for integer indices time-slices the solution instead). The
# pullback is built directly rather than reused from the 2-arg rule: routing the
# `length(syms) × ntime` cotangent through `Zygote.pullback(getindex, VA, sym)`
# would project it onto the (differently shaped) 2-arg primal and truncate it.
@adjoint function Base.getindex(
        VA::ODESolution{T}, sym::Union{Tuple, AbstractVector}, ::Colon
    ) where {T}
    function ODESolution_getindex_colon_pullback(Δ)
        (odesolution_getindex_cotangent(VA, sym, Δ), nothing, nothing)
    end
    VA[sym, :], ODESolution_getindex_colon_pullback
end

@adjoint function Base.getindex(VA::SciMLBase.AbstractNonlinearSolution, sym)
    function NonlinearSolution_getindex_pullback(Δ)
        i = symbolic_type(sym) != NotSymbolic() ? variable_index(VA, sym) : sym
        if is_observed(VA, sym)
            f = observed(VA, sym)
            p = parameter_values(VA)
            u = state_values(VA)
            _, back = Zygote.pullback(u, p) do u, p
                f.f_oop(u, p)
            end
            gs = back(Δ)
            ((u = gs[1], prob = (p = gs[2],)), nothing)
        elseif i === nothing
            throw(error("Zygote AD of purely-symbolic slicing for observed quantities is not yet supported. Work around this by using `A[sym,i]` to access each element sequentially in the function being differentiated."))
        elseif i isa Int && VA.u isa Number
            (Δ, nothing)
        else
            VA = recursivecopy(VA)
            recursivefill!(VA, zero(eltype(VA)))
            v = view(VA, i, ntuple(_ -> :, ndims(VA) - 1)...)
            copyto!(v, Δ)
            (VA, nothing)
        end
    end
    VA[sym], NonlinearSolution_getindex_pullback
end

@adjoint function ODESolution{
        T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15,
    }(
        u,
        args...
    ) where {
        T1, T2, T3, T4, T5, T6, T7, T8,
        T9, T10, T11, T12, T13, T14, T15,
    }
    function ODESolutionAdjoint(ȳ)
        (ȳ, ntuple(_ -> nothing, length(args))...)
    end

    ODESolution{T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15}(
            u, args...
        ),
        ODESolutionAdjoint
end

@adjoint function SDEProblem{uType, tType, isinplace, P, NP, F, G, K, ND}(
        u,
        args...
    ) where
    {uType, tType, isinplace, P, NP, F, G, K, ND}
    function SDEProblemAdjoint(ȳ)
        (ȳ, ntuple(_ -> nothing, length(args))...)
    end

    SDEProblem{uType, tType, isinplace, P, NP, F, G, K, ND}(u, args...), SDEProblemAdjoint
end

@adjoint function NonlinearSolution{T, N, uType, R, P, A, O, uType2}(
        u,
        args...
    ) where {
        T,
        N,
        uType,
        R,
        P,
        A,
        O,
        uType2,
    }
    function NonlinearSolutionAdjoint(ȳ)
        (ȳ, ntuple(_ -> nothing, length(args))...)
    end
    NonlinearSolution{T, N, uType, R, P, A, O, uType2}(u, args...), NonlinearSolutionAdjoint
end

@adjoint function literal_getproperty(sol::SciMLBase.LinearSolution, ::Val{:u})
    function solu_adjoint(Δ)
        zerou = zero(sol.u)
        _Δ = @. ifelse(Δ === nothing, zerou, Δ)
        (SciMLBase.build_linear_solution(sol.alg, _Δ, sol.resid, sol.cache),)
    end
    sol.u, solu_adjoint
end

@adjoint function Base.getindex(sol::SciMLBase.LinearSolution, i::Integer)
    function LinearSolution_getindex_pullback(Δ)
        du = zero(sol.u)
        du[i] = Δ
        (SciMLBase.build_linear_solution(sol.alg, du, sol.resid, sol.cache), nothing)
    end
    sol[i], LinearSolution_getindex_pullback
end

@adjoint function literal_getproperty(
        sol::SciMLBase.OptimizationSolution,
        ::Val{:u}
    )
    function solu_adjoint(Δ)
        zerou = zero(sol.u)
        _Δ = @. ifelse(Δ === nothing, zerou, Δ)
        (build_solution(sol.cache, sol.alg, _Δ, sol.objective),)
    end
    sol.u, solu_adjoint
end

# Under RecursiveArrayTools v4, `AbstractVectorOfArray` (including
# `EnsembleSolution` and `VectorOfArray`) is an `AbstractArray` whose iteration
# yields scalars in column-major order. Cotangents for `tmap`/`responsible_map`
# outputs can arrive wrapped in those containers (e.g. from the
# `EnsembleSolution` constructor adjoint above), so they must be unwrapped to
# the plain vector of per-element tangents before zipping them with the
# pullbacks.
function unwrap_map_cotangent(Δ)
    while Δ isa RecursiveArrayTools.AbstractVectorOfArray
        Δ = Δ.u
    end
    return Δ
end

function ∇tmap(cx, f, args...)
    ys_and_backs = SciMLBase.tmap((args...) -> ZygoteRules._pullback(cx, f, args...), args...)
    return if isempty(ys_and_backs)
        ys_and_backs, _ -> (NoTangent(), NoTangent())
    else
        ys, backs = Zygote.unzip(ys_and_backs)
        function ∇tmap_internal(Δ)
            Δ = unwrap_map_cotangent(Δ)
            Δf_and_args_zipped = SciMLBase.tmap((f, δ) -> f(δ), backs, Δ)
            Δf_and_args = Zygote.unzip(Δf_and_args_zipped)
            Δf = reduce(Zygote.accum, Δf_and_args[1])
            return (Δf, Δf_and_args[2:end]...)
        end
        ys, ∇tmap_internal
    end
end

function ∇responsible_map(cx, f, args...)
    ys_and_backs = SciMLBase.responsible_map(
        (args...) -> ZygoteRules._pullback(cx, f, args...),
        args...
    )
    return if isempty(ys_and_backs)
        ys_and_backs, _ -> (NoTangent(), NoTangent())
    else
        ys, backs = Zygote.unzip(ys_and_backs)
        ys,
            function ∇responsible_map_internal(Δ)
                Δ = unwrap_map_cotangent(Δ)
                # Apply pullbacks in reverse order. Needed for correctness if `f` is stateful.
                Δf_and_args_zipped = SciMLBase.responsible_map(
                    (f, δ) -> f(δ),
                    Zygote._tryreverse(
                        SciMLBase.responsible_map,
                        backs, Δ
                    )...
                )
                Δf_and_args = Zygote.unzip(
                    Zygote._tryreverse(
                        SciMLBase.responsible_map,
                        Δf_and_args_zipped
                    )
                )
                Δf = reduce(Zygote.accum, Δf_and_args[1])
                return (Δf, Δf_and_args[2:end]...)
        end
    end
end

@adjoint function SciMLBase.tmap(f, args::Union{AbstractArray, Tuple}...)
    ∇tmap(__context__, f, args...)
end

@adjoint function SciMLBase.responsible_map(
        f,
        args::Union{
            AbstractArray, Tuple,
        }...
    )
    ∇responsible_map(__context__, f, args...)
end

end
