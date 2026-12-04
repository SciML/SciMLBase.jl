"""
$(TYPEDEF)

Counters collected by a differential equation solver while constructing a
solution.

`DEStats` is stored in the `stats` field of differential equation solutions when
the solver reports work counters. The counters are intended for diagnostics and
performance analysis; they are not part of the mathematical solution. Solvers
that do not track a counter should leave it at the package's documented default,
commonly `0` or the `DEStats()` sentinel value.

## Fields

  - `nf`: Number of function evaluations. For split functions such as an
    implicit-explicit `SplitFunction`, this counts evaluations of the first
    function.
  - `nf2`: Number of evaluations of the second function for split functions.
    This is usually zero for non-split problems.
  - `nw`: Number of `W = I - gamma*J` or `W = I/gamma - J` matrices constructed
    during the solving process.
  - `nsolve`: Number of linear solves required during the integration.
  - `njacs`: Number of Jacobians constructed during the integration.
  - `nnonliniter`: Total nonlinear solver iterations.
  - `nnonlinconvfail`: Number of nonlinear solver convergence failures.
  - `nfpiter`: Total fixed-point solver iterations.
  - `nfpconvfail`: Number of fixed-point solver convergence failures.
  - `ncondition`: Number of callback condition-function calls.
  - `naccept`: Number of accepted steps.
  - `nreject`: Number of rejected steps.
  - `maxeig`: Maximum eigenvalue estimate recorded by algorithms that compute
    one, such as some auto-switching methods.
"""
mutable struct DEStats
    nf::Int
    nf2::Int
    nw::Int
    nsolve::Int
    njacs::Int
    nnonliniter::Int
    nnonlinconvfail::Int
    nfpiter::Int
    nfpconvfail::Int
    ncondition::Int
    naccept::Int
    nreject::Int
    maxeig::Float64
end

DEStats(x::Int = -1) = DEStats(x, x, x, x, x, x, x, x, x, x, x, x, 0.0)

function Base.show(io::IO, ::MIME"text/plain", s::DEStats)
    println(io, summary(s))
    @printf io "%-50s %-d\n" "Number of function 1 evaluations:" s.nf
    @printf io "%-50s %-d\n" "Number of function 2 evaluations:" s.nf2
    @printf io "%-50s %-d\n" "Number of W matrix evaluations:" s.nw
    @printf io "%-50s %-d\n" "Number of linear solves:" s.nsolve
    @printf io "%-50s %-d\n" "Number of Jacobians created:" s.njacs
    @printf io "%-50s %-d\n" "Number of nonlinear solver iterations:" s.nnonliniter
    @printf io "%-50s %-d\n" "Number of nonlinear solver convergence failures:" s.nnonlinconvfail
    @printf io "%-50s %-d\n" "Number of fixed-point solver iterations:" s.nfpiter
    @printf io "%-50s %-d\n" "Number of fixed-point solver convergence failures:" s.nfpconvfail
    @printf io "%-50s %-d\n" "Number of callback condition calls:" s.ncondition
    @printf io "%-50s %-d\n" "Number of accepted steps:" s.naccept
    @printf io "%-50s %-d" "Number of rejected steps:" s.nreject
    return iszero(s.maxeig) || @printf io "\n%-50s %-e" "Maximum eigenvalue recorded:" s.maxeig
end

function Base.merge(a::DEStats, b::DEStats)
    return DEStats(
        a.nf + b.nf,
        a.nf2 + b.nf2,
        a.nw + b.nw,
        a.nsolve + b.nsolve,
        a.njacs + b.njacs,
        a.nnonliniter + b.nnonliniter,
        a.nnonlinconvfail + b.nnonlinconvfail,
        a.nfpiter + b.nfpiter,
        a.nfpconvfail + b.nfpconvfail,
        a.ncondition + b.ncondition,
        a.naccept + b.naccept,
        a.nreject + b.nreject,
        max(a.maxeig, b.maxeig)
    )
end

"""
$(TYPEDEF)

Representation of the solution to an ordinary differential equation defined by an ODEProblem.

## DESolution Interface

For more information on interacting with `DESolution` types, check out the Solution Handling
page of the DifferentialEquations.jl documentation.

<https://docs.sciml.ai/DiffEqDocs/stable/basics/solution/>

## Fields

  - `u`: the representation of the ODE solution. Given as an array of solutions, where `u[i]`
    corresponds to the solution at time `t[i]`. It is recommended in most cases one does not
    access `sol.u` directly and instead use the array interface described in the Solution
    Handling page of the DifferentialEquations.jl documentation.
  - `t`: the time points corresponding to the saved values of the ODE solution.
  - `prob`: the original ODEProblem that was solved.
  - `alg`: the algorithm type used by the solver.
  - `stats`: statistics of the solver, such as the number of function evaluations required,
    number of Jacobians computed, and more.
  - `retcode`: the return code from the solver. Used to determine whether the solver solved
    successfully, whether it terminated early due to a user-defined callback, or whether it
    exited due to an error. For more details, see
    [the return code documentation](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#retcodes).
  - `global_error`: an estimate of the global (accumulated) error of the solution, or
    `nothing` when the algorithm does not compute one (see [`has_global_error`](@ref)).
    When present it is an array matching `u`, with `global_error[i]` the estimated global
    error of `u[i]` at `t[i]`.
"""
struct ODESolution{
        T, N, uType, uType2, DType, tType, rateType, discType, P, A, IType, S,
        AC <: Union{Nothing, Vector{Int}}, R, O, V, GE, RC,
    } <:
    AbstractODESolution{T, N, uType}
    u::uType
    u_analytic::uType2
    errors::DType
    t::tType
    k::rateType
    discretes::discType
    prob::P
    alg::A
    interp::IType
    dense::Bool
    tslocation::Int
    stats::S
    alg_choice::AC
    retcode::RC
    resid::R
    original::O
    saved_subsystem::V
    # Estimate of the global (accumulated) error, populated by solvers/wrappers
    # for which `has_global_error(alg)` is `true`; `nothing` otherwise. When
    # present it matches `u`: a vector of per-time-point error estimates.
    global_error::GE
end

function ConstructionBase.constructorof(::Type{O}) where {T, N, O <: ODESolution{T, N}}
    return ODESolution{T, N}
end

function ConstructionBase.setproperties(
        sol::ODESolution{T, N}, patch::NamedTuple
    ) where {T, N}
    u = get(patch, :u, sol.u)
    new_T, new_N = if haskey(patch, :u)
        eltype(eltype(u)), u === nothing || eltype(u) === Nothing ? 2 : ndims(eltype(u)) + 1
    else
        T, N
    end
    patch = merge(getproperties(sol), patch)
    return ODESolution{new_T, new_N}(
        patch.u, patch.u_analytic, patch.errors, patch.t, patch.k,
        patch.discretes, patch.prob, patch.alg, patch.interp, patch.dense, patch.tslocation, patch.stats,
        patch.alg_choice, patch.retcode, patch.resid, patch.original, patch.saved_subsystem,
        patch.global_error
    )
end


function ODESolution{T, N}(
        u, u_analytic, errors, t, k, discretes, prob, alg, interp, dense,
        tslocation, stats, alg_choice, retcode, resid,
        original, saved_subsystem, global_error = nothing
    ) where {T, N}
    return ODESolution{
        T, N, typeof(u), typeof(u_analytic), typeof(errors), typeof(t),
        typeof(k), typeof(discretes), typeof(prob), typeof(alg), typeof(interp),
        typeof(stats), typeof(alg_choice), typeof(resid), typeof(original),
        typeof(saved_subsystem), typeof(global_error), typeof(retcode),
    }(
        u, u_analytic, errors, t, k, discretes, prob, alg, interp,
        dense, tslocation, stats, alg_choice, retcode, resid, original,
        saved_subsystem, global_error
    )
end

error_if_observed_derivative(_, _, ::Type{Val{0}}) = nothing
function error_if_observed_derivative(sys, idx, ::Type)
    return if symbolic_type(idx) != NotSymbolic() && is_observed(sys, idx) ||
            symbolic_type(idx) == NotSymbolic() && any(x -> is_observed(sys, x), idx)
        error(
            """
            Cannot interpolate derivatives of observed variables. A possible solution could be
            interpolating the symbolic expression that evaluates to the derivative of the
            observed variable or using DataInterpolations.jl.
            """
        )
    end
end

function SymbolicIndexingInterface.is_parameter_timeseries(::Type{S}) where {
        T1, T2, T3, T4, T5, T6, T7,
        S <: ODESolution{T1, T2, T3, T4, T5, T6, T7, <:ParameterTimeseriesCollection},
    }
    return Timeseries()
end

function _hold_discrete(disc_u, disc_t, t::Number)
    idx = searchsortedlast(disc_t, t)
    if idx == firstindex(disc_t) - 1
        isempty(disc_t) &&
            error("Cannot access discrete variable at time $t: none of its values were saved")
        error("Cannot access discrete variable at time $t before initial save $(first(disc_t))")
    end
    return disc_u[idx]
end

function hold_discrete(disc_u, disc_t, t::Number)
    val = _hold_discrete(disc_u, disc_t, t)
    return DiffEqArray([val], [t])
end

function hold_discrete(disc_u, disc_t, t::AbstractVector{<:Number})
    return DiffEqArray(_hold_discrete.((disc_u,), (disc_t,), t), t)
end

function get_interpolated_discretes(sol::AbstractODESolution, t, deriv, continuity)
    is_parameter_timeseries(sol) == Timeseries() || return nothing

    discs::ParameterTimeseriesCollection = get_parameter_timeseries_collection(sol)
    interp_discs = map(discs) do partition
        hold_discrete(partition.u, partition.t, t)
    end
    return ParameterTimeseriesCollection(interp_discs, parameter_values(discs))
end

function is_discrete_expression(indp, expr)
    ts_idxs = get_all_timeseries_indexes(indp, expr)
    return length(ts_idxs) > 1 || length(ts_idxs) == 1 && only(ts_idxs) != ContinuousTimeseries()
end

function (sol::AbstractODESolution)(
        t, ::Type{deriv} = Val{0}; idxs = nothing,
        continuity = :left
    ) where {deriv}
    if t isa IndexedClock
        t = canonicalize_indexed_clock(t, sol)
    end
    return sol(t, deriv, idxs, continuity)
end
function (sol::AbstractODESolution)(
        v, t, ::Type{deriv} = Val{0}; idxs = nothing,
        continuity = :left
    ) where {deriv}
    if t isa IndexedClock
        t = canonicalize_indexed_clock(t, sol)
    end
    return sol.interp(v, t, idxs, deriv, sol.prob.p, continuity)
end

function (sol::AbstractODESolution)(
        t::Number, ::Type{deriv}, idxs::Nothing,
        continuity
    ) where {deriv}
    return sol.interp(t, idxs, deriv, sol.prob.p, continuity)
end

function (sol::AbstractODESolution)(
        t::AbstractVector{<:Number}, ::Type{deriv},
        idxs::Nothing, continuity
    ) where {deriv}
    discretes = get_interpolated_discretes(sol, t, deriv, continuity)
    return augment(sol.interp(t, idxs, deriv, sol.prob.p, continuity), sol; discretes)
end

function (sol::AbstractODESolution)(
        t::Number, ::Type{deriv}, idxs::Integer,
        continuity
    ) where {deriv}
    return sol.interp(t, idxs, deriv, sol.prob.p, continuity)
end
function (sol::AbstractODESolution)(
        t::Number, ::Type{deriv},
        idxs::AbstractVector{<:Integer},
        continuity
    ) where {deriv}
    if isempty(idxs)
        return eltype(eltype(sol.u))[]
    end
    if eltype(sol.u) <: Number
        idxs = only(idxs)
    end
    return sol.interp(t, idxs, deriv, sol.prob.p, continuity)
end
function (sol::AbstractODESolution)(
        t::AbstractVector{<:Number}, ::Type{deriv},
        idxs::Integer, continuity
    ) where {deriv}
    A = sol.interp(t, idxs, deriv, sol.prob.p, continuity)
    p = hasproperty(sol.prob, :p) ? sol.prob.p : nothing
    return DiffEqArray(A.u, A.t, p, sol; sol.interp, sol.dense)
end
function (sol::AbstractODESolution)(
        t::AbstractVector{<:Number}, ::Type{deriv},
        idxs::AbstractVector{<:Integer},
        continuity
    ) where {deriv}
    if isempty(idxs)
        return map(_ -> eltype(eltype(sol.u))[], t)
    end
    if eltype(sol.u) <: Number
        idxs = only(idxs)
    end
    A = sol.interp(t, idxs, deriv, sol.prob.p, continuity)
    p = hasproperty(sol.prob, :p) ? sol.prob.p : nothing
    return DiffEqArray(A.u, A.t, p, sol; sol.interp, sol.dense)
end

function _observed_problem_state(sol, u, p, t)
    return ProblemState(;
        u, p, t,
        h = is_markovian(sol) ? nothing : get_history_function(sol)
    )
end

function _observed_at_times(sol, getter, interp_data, t, p)
    if is_markovian(sol)
        interp_sol = augment(interp_data, sol)
        return getter(interp_sol)
    end
    return map(eachindex(t)) do ti
        getter(_observed_problem_state(sol, interp_data.u[ti], p, t[ti]))
    end
end

function (sol::AbstractODESolution)(
        t::Number, ::Type{deriv}, idxs,
        continuity
    ) where {deriv}
    symbolic_type(idxs) == NotSymbolic() && error("Incorrect specification of `idxs`")
    error_if_observed_derivative(sol, idxs, deriv)
    ps = parameter_values(sol)
    if is_parameter(sol, idxs) && !is_timeseries_parameter(sol, idxs)
        return getp(sol, idxs)(ps)
    end
    if is_parameter_timeseries(sol) == Timeseries() && is_discrete_expression(sol, idxs)
        discs::ParameterTimeseriesCollection = get_parameter_timeseries_collection(sol)
        ps = parameter_values(discs)
        for ts_idx in eachindex(discs)
            partition = discs[ts_idx]
            interp_val = _hold_discrete(partition.u, partition.t, t)
            ps = with_updated_parameter_timeseries_values(sol, ps, ts_idx => interp_val)
        end
    end
    state = _observed_problem_state(
        sol, sol.interp(t, nothing, deriv, ps, continuity), ps, t
    )
    return getsym(sol, idxs)(state)
end

function (sol::AbstractODESolution)(
        t::Number, ::Type{deriv}, idxs::AbstractVector,
        continuity
    ) where {deriv}
    if symbolic_type(idxs) == NotSymbolic() &&
            any(isequal(NotSymbolic()), symbolic_type.(idxs))
        error("Incorrect specification of `idxs`")
    end
    if symbolic_type(idxs) == NotSymbolic() && isempty(idxs)
        return eltype(eltype(sol.u))[]
    end
    error_if_observed_derivative(sol, idxs, deriv)
    ps = parameter_values(sol)
    if is_parameter_timeseries(sol) == Timeseries() && is_discrete_expression(sol, idxs)
        discs::ParameterTimeseriesCollection = get_parameter_timeseries_collection(sol)
        ps = parameter_values(discs)
        for ts_idx in eachindex(discs)
            partition = discs[ts_idx]
            interp_val = _hold_discrete(partition.u, partition.t, t)
            ps = with_updated_parameter_timeseries_values(sol, ps, ts_idx => interp_val)
        end
    end
    state = _observed_problem_state(
        sol, sol.interp(t, nothing, deriv, ps, continuity), ps, t
    )
    return getsym(sol, idxs)(state)
end

function (sol::AbstractODESolution)(
        t::AbstractVector{<:Number}, ::Type{deriv}, idxs,
        continuity
    ) where {deriv}
    symbolic_type(idxs) == NotSymbolic() && error("Incorrect specification of `idxs`")
    error_if_observed_derivative(sol, idxs, deriv)
    p = hasproperty(sol.prob, :p) ? sol.prob.p : nothing
    getter = getsym(sol, idxs)
    if is_parameter_timeseries(sol) == NotTimeseries() || !is_discrete_expression(sol, idxs)
        interp_data = sol.interp(t, nothing, deriv, p, continuity)
        return DiffEqArray(
            _observed_at_times(sol, getter, interp_data, t, p), t, p, sol;
            sol.interp, sol.dense
        )
    end
    discretes = get_interpolated_discretes(sol, t, deriv, continuity)
    interp_sol = sol.interp(t, nothing, deriv, p, continuity)
    u = map(eachindex(t)) do ti
        ps = parameter_values(discretes)
        for i in eachindex(discretes)
            ps = with_updated_parameter_timeseries_values(sol, ps, i => discretes[i, ti])
        end
        return getter(_observed_problem_state(sol, interp_sol.u[ti], ps, t[ti]))
    end
    return DiffEqArray(
        u, t, p, sol; discretes,
        sol.interp, sol.dense
    )
end

function (sol::AbstractODESolution)(
        t::AbstractVector{<:Number}, ::Type{deriv},
        idxs::AbstractVector, continuity
    ) where {deriv}
    if symbolic_type(idxs) == NotSymbolic() && isempty(idxs)
        return map(_ -> eltype(eltype(sol.u))[], t)
    end
    error_if_observed_derivative(sol, idxs, deriv)
    p = hasproperty(sol.prob, :p) ? sol.prob.p : nothing
    getter = getsym(sol, idxs)
    if is_parameter_timeseries(sol) == NotTimeseries() || !is_discrete_expression(sol, idxs)
        interp_data = sol.interp(t, nothing, deriv, p, continuity)
        return DiffEqArray(
            _observed_at_times(sol, getter, interp_data, t, p), t, p, sol;
            interp = sol.interp, dense = sol.dense
        )
    end
    discretes = get_interpolated_discretes(sol, t, deriv, continuity)
    interp_sol = sol.interp(t, nothing, deriv, p, continuity)
    u = map(eachindex(t)) do ti
        ps = parameter_values(discretes)
        for i in eachindex(discretes)
            ps = with_updated_parameter_timeseries_values(sol, ps, i => discretes[i, ti])
        end
        return getter(_observed_problem_state(sol, interp_sol.u[ti], ps, t[ti]))
    end
    return DiffEqArray(
        u, t, p, sol; discretes,
        sol.interp, sol.dense
    )
end

struct DDESolutionHistoryWrapper{T}
    sol::T
end

_is_solution_prehistory(prob, t) = false

function _is_solution_prehistory(prob::Union{AbstractDDEProblem, AbstractSDDEProblem}, t::Number)
    tstart, tend = prob.tspan
    return tend < tstart ? t > tstart : t < tstart
end

function _evaluate_problem_history(h, deriv::Type{Val{i}}, idxs, args...) where {i}
    # Delay solvers use the plain history method for value queries when it is available.
    if i == 0
        if idxs === nothing
            applicable(h, args...) && return h(args...)
        else
            argtypes = map(arg -> arg isa Type ? Type{arg} : typeof(arg), args)
            hasmethod(h, Tuple{argtypes...}, (:idxs,)) && return h(args...; idxs)
        end
    end
    return idxs === nothing ? h(args..., deriv) : h(args..., deriv; idxs)
end

function (w::DDESolutionHistoryWrapper)(
        p, t, deriv::Type{Val{i}} = Val{0}; idxs = nothing
    ) where {i}
    if _is_solution_prehistory(w.sol.prob, t)
        return _evaluate_problem_history(get_history_function(w.sol.prob), deriv, idxs, p, t)
    end
    return w.sol(t, deriv; idxs)
end

function (w::DDESolutionHistoryWrapper)(
        p, t::AbstractVector{<:Number}, deriv::Type{Val{i}} = Val{0}; idxs = nothing
    ) where {i}
    sol = w.sol
    if (idxs isa AbstractVector && isempty(idxs)) ||
            !any(ti -> _is_solution_prehistory(sol.prob, ti), t)
        return sol(t, deriv; idxs)
    end
    u = map(ti -> w(p, ti, deriv; idxs), t)
    return DiffEqArray(u, t, parameter_values(sol), sol; sol.interp, sol.dense)
end

function (w::DDESolutionHistoryWrapper)(
        out, p, t, deriv::Type{Val{i}} = Val{0}; idxs = nothing
    ) where {i}
    if _is_solution_prehistory(w.sol.prob, t)
        return _evaluate_problem_history(get_history_function(w.sol.prob), deriv, idxs, out, p, t)
    end
    return w.sol(out, t, deriv; idxs)
end

function SymbolicIndexingInterface.get_history_function(sol::AbstractODESolution)
    return DDESolutionHistoryWrapper(sol)
end

# public API, used by MTK
"""
    create_parameter_timeseries_collection(sys, ps, tspan)

Create the discrete parameter time-series storage for a solution.

`sys` is a symbolic index provider, `ps` is the parameter object used by the
problem or integrator, and `tspan` is the solve time span. Return a
`SymbolicIndexingInterface.ParameterTimeseriesCollection` when the system has
time-series parameters that should be saved alongside the continuous state.
Return `nothing` when there are no such parameters.

Implementations should allocate one time-series buffer per discrete parameter
partition and make `parameter_values(collection)` return the parameter object
that should be updated during interpolation and symbolic indexing. The fallback
delegates to `symbolic_container(sys)` when available and otherwise returns
`nothing`.
"""
function create_parameter_timeseries_collection(sys, ps, tspan)
    if hasmethod(symbolic_container, Tuple{typeof(sys)})
        return create_parameter_timeseries_collection(symbolic_container(sys), ps, tspan)
    else
        return nothing
    end
end

const PeriodicDiffEqArray = DiffEqArray{T, N, A, B} where {T, N, A, B <: AbstractRange}

# public API, used by MTK
"""
    get_saveable_values(sys, ps, timeseries_idx)

Return the values that should be appended to a discrete parameter time series.

`timeseries_idx` selects the time-series partition to save from parameter object
`ps`. The returned value must match the element type and shape of the buffer
created by [`create_parameter_timeseries_collection`](@ref) for that partition.
Return `nothing` when no value should be saved for `timeseries_idx`; in that
case [`save_discretes!`](@ref) leaves the corresponding time series unchanged.
"""
function get_saveable_values(sys, ps, timeseries_idx)
    return get_saveable_values(symbolic_container(sys), ps, timeseries_idx)
end

"""
    save_discretes!(integ::DEIntegrator, timeseries_idx)

Save one discrete parameter time-series partition at the integrator's current
time.

This obtains the current parameter object from `integ`, calls
[`get_saveable_values`](@ref), and appends the returned values to the solution's
discrete storage for `timeseries_idx`. If `get_saveable_values` returns
`nothing`, no value is saved. When `skip_duplicates = true`, an implementation
may avoid appending a second value at the same saved time.
"""
function save_discretes!(integ::DEIntegrator, timeseries_idx; skip_duplicates = false)
    is_parameter_timeseries(integ.sol) == Timeseries() || return
    inner_sol = get_sol(integ)
    vals = get_saveable_values(inner_sol, parameter_values(integ), timeseries_idx)
    vals === nothing && return
    return save_discretes!(integ.sol, current_time(integ), vals, timeseries_idx; skip_duplicates)
end

save_discretes!(args...) = nothing

# public API, used by MTK
function save_discretes!(sol::AbstractODESolution, t, vals, timeseries_idx; skip_duplicates = false)
    is_parameter_timeseries(sol) == Timeseries() || return
    disc::ParameterTimeseriesCollection = get_parameter_timeseries_collection(sol)
    return _save_discretes_internal!(disc[timeseries_idx], t, vals; skip_duplicates)
end

function _save_discretes_internal!(A::AbstractDiffEqArray, t, vals; skip_duplicates = false)
    if skip_duplicates && !isempty(A.t) && isequal(t, A.t[end])
        return
    end
    push!(A.t, t)
    return push!(A.u, vals)
end

function _save_discretes_internal!(A::PeriodicDiffEqArray, t, vals; skip_duplicates = false)
    if skip_duplicates && !isempty(A.u) && isequal(A.t[length(A.u)], t)
        return
    end
    idx = length(A.u) + 1
    if A.t[idx] ≉ t
        error("Tried to save periodic discrete value with timeseries $(A.t) at time $t")
    end
    return push!(A.u, vals)
end

function build_solution(
        prob::Union{AbstractODEProblem, AbstractDDEProblem},
        alg, t, u; timeseries_errors = length(u) > 2,
        dense = false, dense_errors = dense,
        calculate_error = true,
        k = nothing,
        alg_choice = nothing,
        interp = LinearInterpolation(t, u),
        retcode = ReturnCode.Default, stats = nothing,
        resid = nothing, original = nothing,
        saved_subsystem = nothing,
        global_error = nothing,
        kwargs...
    )
    T = eltype(eltype(u))

    if prob.u0 === nothing
        N = 2
    elseif prob isa BVProblem && !hasmethod(size, Tuple{typeof(prob.u0)})
        __u0 = hasmethod(prob.u0, Tuple{typeof(prob.p), typeof(first(prob.tspan))}) ?
            prob.u0(prob.p, first(prob.tspan)) : prob.u0(first(prob.tspan))
        N = length((size(__u0)..., length(u)))
    else
        N = ndims(eltype(u)) + 1
    end

    if prob.f isa Tuple
        f = prob.f[1]
    else
        f = prob.f
    end

    ps = parameter_values(prob)
    if has_sys(prob.f)
        sswf = if saved_subsystem === nothing
            prob.f.sys
        else
            SavedSubsystemWithFallback(saved_subsystem, prob.f.sys)
        end
        discretes = create_parameter_timeseries_collection(sswf, ps, prob.tspan)
    else
        discretes = nothing
    end
    if has_analytic(f)
        u_analytic = Vector{typeof(prob.u0)}()
        errors = Dict{Symbol, real(eltype(prob.u0))}()
        sol = ODESolution{T, N}(
            u,
            u_analytic,
            errors,
            t, k,
            discretes,
            prob,
            alg,
            interp,
            dense,
            0,
            stats,
            alg_choice,
            retcode,
            resid,
            original,
            saved_subsystem,
            global_error
        )
        if calculate_error
            calculate_solution_errors!(
                sol; timeseries_errors,
                dense_errors
            )
        end
        return sol
    else
        return ODESolution{T, N}(
            u,
            nothing,
            nothing,
            t, k,
            discretes,
            prob,
            alg,
            interp,
            dense,
            0,
            stats,
            alg_choice,
            retcode,
            resid,
            original,
            saved_subsystem,
            global_error
        )
    end
end

"""
    calculate_solution_errors!(sol; fill_uanalytic = true, timeseries_errors = true, dense_errors = true)

Compute the error estimates of a solution against the analytical solution of its problem
(`sol.prob.f.analytic`) and store them in `sol.errors`. With `fill_uanalytic = true`, the
analytical solution values are first filled into `sol.u_analytic`. `timeseries_errors`
controls computation of errors at the saved time points and `dense_errors` controls
computation of errors using the dense interpolation. Used by solutions that have a known
analytic solution (e.g. for convergence testing).
"""
function calculate_solution_errors!(
        sol::AbstractODESolution; fill_uanalytic = true,
        timeseries_errors = true, dense_errors = true
    )
    f = sol.prob.f

    if fill_uanalytic
        for i in 1:size(sol.u, 1)
            if sol.prob isa AbstractDDEProblem
                push!(
                    sol.u_analytic,
                    f.analytic(sol.prob.u0, sol.prob.h, sol.prob.p, sol.t[i])
                )
            else
                push!(sol.u_analytic, f.analytic(sol.prob.u0, sol.prob.p, sol.t[i]))
            end
        end
    end

    save_everystep = length(sol.u) > 2
    return if !isempty(sol.u_analytic)
        sol.errors[:final] = norm(recursive_mean(abs.(sol.u[end] .- sol.u_analytic[end])))

        if save_everystep && timeseries_errors
            sol.errors[:l∞] = norm(
                maximum(
                    vecvecapply(
                        (x) -> abs.(x),
                        sol.u - sol.u_analytic
                    )
                )
            )
            sol.errors[:l2] = norm(
                sqrt(
                    recursive_mean(
                        vecvecapply(
                            (x) -> float.(x) .^ 2,
                            sol.u - sol.u_analytic
                        )
                    )
                )
            )
            if sol.dense && dense_errors
                densetimes = collect(range(sol.t[1], stop = sol.t[end], length = 100))
                interp_u = sol(densetimes)
                interp_analytic = VectorOfArray(
                    [
                        f.analytic(sol.prob.u0, sol.prob.p, t)
                            for t in densetimes
                    ]
                )
                sol.errors[:L∞] = norm(
                    maximum(
                        vecvecapply(
                            (x) -> abs.(x),
                            interp_u - interp_analytic
                        )
                    )
                )
                sol.errors[:L2] = norm(
                    sqrt(
                        recursive_mean(
                            vecvecapply(
                                (x) -> float.(x) .^ 2,
                                interp_u -
                                    interp_analytic
                            )
                        )
                    )
                )
            end
        end
    end
end

function build_solution(sol::ODESolution{T, N}, u_analytic, errors) where {T, N}
    @reset sol.u_analytic = u_analytic
    return @set sol.errors = errors
end

function solution_new_retcode(sol::ODESolution{T, N}, retcode) where {T, N}
    return @set sol.retcode = retcode
end

function solution_new_tslocation(sol::ODESolution{T, N}, tslocation) where {T, N}
    return @set sol.tslocation = tslocation
end

function solution_new_original_retcode(
        sol::ODESolution{T, N}, original, retcode, resid
    ) where {T, N}
    # Reconstruct the ODESolution directly rather than going through the
    # `@reset` / `ConstructionBase.setproperties` chain. The `@reset` form
    # expands into three sequential `setproperties` calls, each of which
    # threads through `merge(getproperties(sol), patch)` and back through
    # `ODESolution{T, N}(...)`. That call graph exceeds Julia's inference
    # limits for non-trivial callers (e.g. a `::NonlinearSolution` bare
    # annotation on the caller), causing the rebuilt solution's type to
    # widen all the way to `ODESolution` (bare UnionAll). A single direct
    # inner-constructor call preserves the concrete type parameters that
    # inference can derive from `sol` plus the new `original`/`resid`.
    return ODESolution{T, N}(
        sol.u, sol.u_analytic, sol.errors, sol.t, sol.k,
        sol.discretes, sol.prob, sol.alg, sol.interp, sol.dense,
        sol.tslocation, sol.stats, sol.alg_choice, retcode,
        resid, original, sol.saved_subsystem, sol.global_error,
    )
end

function solution_slice(sol::ODESolution{T, N}, I) where {T, N}
    @reset sol.u = sol.u[I]
    @reset sol.u_analytic = sol.u_analytic === nothing ? nothing : sol.u_analytic[I]
    @reset sol.global_error = sol.global_error === nothing ? nothing : sol.global_error[I]
    @reset sol.t = sol.t[I]
    @reset sol.k = sol.dense ? sol.k[I] : sol.k
    return @set sol.dense = false
end

mask_discretes(::Nothing, _, _...) = nothing

function mask_discretes(
        discretes::ParameterTimeseriesCollection, new_t, ::Union{Int, CartesianIndex}
    )
    masked_discretes = map(discretes) do disc
        i = searchsortedlast(disc.t, new_t)
        disc[i:i]
    end
    return ParameterTimeseriesCollection(masked_discretes, parameter_values(discretes))
end

function mask_discretes(discretes::ParameterTimeseriesCollection, new_t, ::AbstractRange)
    mint, maxt = extrema(new_t)
    masked_discretes = map(discretes) do disc
        mini = searchsortedfirst(disc.t, mint)
        maxi = searchsortedlast(disc.t, maxt)
        disc[mini:maxi]
    end
    return ParameterTimeseriesCollection(masked_discretes, parameter_values(discretes))
end

function mask_discretes(discretes::ParameterTimeseriesCollection, new_t, _)
    masked_discretes = map(discretes) do disc
        idxs = map(new_t) do t
            searchsortedlast(disc.t, t)
        end
        disc[idxs]
    end
    return ParameterTimeseriesCollection(masked_discretes, parameter_values(discretes))
end

function sensitivity_solution(sol::ODESolution, u, t)
    T = eltype(eltype(u))

    # handle save_idxs
    u0 = first(u)
    if u0 isa Number
        N = 1
    else
        N = length((size(u0)..., length(u)))
    end

    interp = enable_interpolation_sensitivitymode(sol.interp)
    @reset sol.u = u
    @reset sol.t = t isa Vector ? t : collect(t)
    return @set sol.interp = interp
end

struct LazyInterpolationException <: Exception
    var::Symbol
end

function Base.showerror(io::IO, e::LazyInterpolationException)
    return print(
        io, "The algorithm", e.var,
        " uses lazy interpolation, which is incompatible with `strip_solution`."
    )
end

function strip_solution(sol::ODESolution; strip_alg = false)
    if sol.alg !== nothing && has_lazy_interpolation(sol.alg)
        throw(LazyInterpolationException(nameof(typeof(sol.alg))))
    end

    interp = strip_interpolation(sol.interp)

    @reset sol.interp = interp

    @reset sol.prob = (; p = nothing)

    if strip_alg
        @reset sol.alg = nothing
    end

    return sol
end
