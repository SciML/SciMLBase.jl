"""
$(TYPEDEF)

Counters collected by a nonlinear equation solver while constructing a solution.

`NLStats` is stored in the `stats` field of nonlinear and steady-state solutions
when the solver reports work counters. The fields are intended for diagnostics,
benchmarking, and convergence analysis. Solver packages should document whether a
counter is exact, unavailable, or accumulated across nested solves.

## Fields

  - `nf`: Number of function evaluations.
  - `njacs`: Number of Jacobians created during the solve.
  - `nfactors`: Number of factorizations of Jacobians or linear-system matrices.
  - `nsolve`: Number of linear solves required by the nonlinear method.
  - `nsteps`: Total number of nonlinear solver iterations or accepted nonlinear
    steps, according to the solver's iteration model.
"""
mutable struct NLStats
    nf::Int
    njacs::Int
    nfactors::Int
    nsolve::Int
    nsteps::Int
end

function Base.show(io::IO, ::MIME"text/plain", s::NLStats)
    println(io, summary(s))
    @printf io "%-50s %-d\n" "Number of function evaluations:" s.nf
    @printf io "%-50s %-d\n" "Number of Jacobians created:" s.njacs
    @printf io "%-50s %-d\n" "Number of factorizations:" s.nfactors
    @printf io "%-50s %-d\n" "Number of linear solves:" s.nsolve
    return @printf io "%-50s %-d" "Number of nonlinear solver iterations:" s.nsteps
end

function Base.merge(s1::NLStats, s2::NLStats)
    return NLStats(
        s1.nf + s2.nf, s1.njacs + s2.njacs, s1.nfactors + s2.nfactors,
        s1.nsolve + s2.nsolve, s1.nsteps + s2.nsteps
    )
end

"""
$(TYPEDEF)

Representation of the solution to a nonlinear equation defined by a NonlinearProblem,
or the steady state solution to a differential equation defined by a SteadyStateProblem.

## Fields

  - `u`: the representation of the nonlinear equation's solution.
  - `resid`: the residual of the solution.
  - `prob`: the original NonlinearProblem/SteadyStateProblem that was solved.
  - `alg`: the algorithm type used by the solver.
  - `original`: if the solver is wrapped from an alternative solver ecosystem, such as
    NLsolve.jl, then this is the original return from said solver library.
  - `retcode`: the return code from the solver. Used to determine whether the solver solved
    successfully or whether it exited due to an error. For more details, see
    [the return code documentation](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#retcodes).
  - `left`: if the solver is bracketing method, this is the final left bracket value.
  - `right`: if the solver is bracketing method, this is the final right bracket value.
  - `stats`: statistics of the solver, such as the number of function evaluations required.
  - `timer_outputs`: timing information collected by the solver, or `nothing` when unavailable.
"""
struct NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr, RC, TO} <:
    AbstractNonlinearSolution{T, N}
    u::uType
    resid::R
    prob::P
    alg::A
    retcode::RC
    original::O
    left::uType2
    right::uType2
    stats::S
    trace::Tr
    timer_outputs::TO
end

function NonlinearSolution(
        u, resid, prob, alg, retcode, original, left, right, stats, trace,
        timer_outputs = nothing
    )
    T = eltype(eltype(u))
    N = ndims(u)

    return NonlinearSolution{
        T, N, typeof(u), typeof(resid), typeof(prob), typeof(alg),
        typeof(original), typeof(left), typeof(stats), typeof(trace), typeof(retcode),
        typeof(timer_outputs),
    }(
        u, resid, prob, alg,
        retcode, original, left, right, stats, trace, timer_outputs
    )
end

# Applying `NonlinearSolution` to the ten non-`RC` parameters resolves to a
# UnionAll, which is not callable. This constructor accepts that spelling and
# takes `RC` from `retcode`.
function NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr}(
        u, resid, prob, alg, retcode, original, left, right, stats, trace
    ) where {T, N, uType, R, P, A, O, uType2, S, Tr}
    return NonlinearSolution{
        T, N, uType, R, P, A, O, uType2, S, Tr, typeof(retcode),
    }(
        u, resid, prob, alg,
        retcode, original, left, right, stats, trace
    )
end

function NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr, RC}(
        u, resid, prob, alg, retcode, original, left, right, stats, trace
    ) where {T, N, uType, R, P, A, O, uType2, S, Tr, RC}
    return NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr, RC, Nothing}(
        u, resid, prob, alg, retcode, original, left, right, stats, trace
    )
end

function NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr, RC, Nothing}(
        u, resid, prob, alg, retcode, original, left, right, stats, trace
    ) where {T, N, uType, R, P, A, O, uType2, S, Tr, RC}
    return NonlinearSolution{T, N, uType, R, P, A, O, uType2, S, Tr, RC, Nothing}(
        u, resid, prob, alg, retcode, original, left, right, stats, trace, nothing
    )
end

function solution_new_retcode(sol::NonlinearSolution{T, N}, retcode) where {T, N}
    return @set sol.retcode = retcode
end

"""
    SteadyStateSolution

Alias for [`NonlinearSolution`](@ref), the concrete solution type returned for
[`SteadyStateProblem`](@ref) solves. It follows the nonlinear solution field and
array interfaces; the stored `prob` identifies the result as a steady-state
solve.
"""
const SteadyStateSolution = NonlinearSolution

get_p(p::AbstractNonlinearSolution) = p.prob.p

function build_solution(
        prob::Union{AbstractNonlinearProblem, SCCNonlinearProblem},
        alg, u, resid; calculate_error = true,
        retcode = ReturnCode.Default,
        original = nothing,
        left = nothing,
        right = nothing,
        stats = nothing,
        trace = nothing,
        timer_outputs = nothing,
        kwargs...
    )
    return NonlinearSolution(
        u, resid, prob, alg, retcode,
        original, left, right, stats, trace, timer_outputs
    )
end

function strip_solution(sol::NonlinearSolution)
    @reset sol.prob = (; p = nothing)
    @reset sol.alg = nothing
    @reset sol.original = nothing
    return sol
end

"""
    sensitivity_solution(sol, u)
    sensitivity_solution(sol, u, t)

Return a solution with state values replaced by sensitivity-compatible values.

# Arguments

  - `sol`: A nonlinear, ODE, or RODE solution whose solver metadata should be
    preserved.
  - `u`: Replacement state values, ordered consistently with the returned solution's
    saved values.
  - `t`: Replacement saved times for time-dependent solutions. This argument is not
    used by nonlinear solutions.

# Returns

A solution of the same family as `sol`, preserving problem, algorithm, return-code,
and solver metadata while replacing its state values and, for time-dependent solutions,
saved times. Time-dependent solutions enable interpolation sensitivity mode.

# Developer Interface

Sensitivity packages call this after differentiating a solve to construct a result that
retains the original solution's SciML interface. Methods must preserve all metadata not
explicitly replaced and must require `u` and `t` to have compatible saved-value layouts.
Packages defining a new public solution family may add a narrowly dispatched method when
that family has a distinct reconstruction invariant.
"""
function sensitivity_solution(sol::AbstractNonlinearSolution, u)
    # Some of the subtypes might not have a trace field
    trace = hasfield(typeof(sol), :trace) ? sol.trace : nothing
    timer_outputs = hasfield(typeof(sol), :timer_outputs) ? sol.timer_outputs : nothing

    return NonlinearSolution(
        u, sol.resid, sol.prob, sol.alg, sol.retcode,
        sol.original, sol.left, sol.right, sol.stats, trace, timer_outputs
    )
end
