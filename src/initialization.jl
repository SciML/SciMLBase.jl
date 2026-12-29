"""
    $(TYPEDEF)

Solver-author metadata for override-based initialization.

`OverrideInitData` is stored on SciMLFunction wrappers in the
`initialization_data` field. When `get_initial_values` is called with
[`OverrideInit`](@ref), SciMLBase optionally updates `initializeprob` from the
current value provider, solves that initialization problem, then maps the
initialization solution back to the original problem's state and parameter
objects, with an optional map for the initial derivative.

The initialization problem must be a nonlinear-style SciML problem accepted by
the constructor below, such as `NonlinearProblem`,
`NonlinearLeastSquaresProblem`, `SCCNonlinearProblem`, `ImmutableNonlinearProblem`,
or `HomotopyProblem`. If the initialization problem is trivial, for example a
nonlinear problem with no initial unknowns, no nonlinear solver algorithm or
tolerances are required and the mapping hooks are applied directly.

# Fields

$(TYPEDFIELDS)
"""
struct OverrideInitData{
        IProb, UIProb, IProbMap, IProbPmap, M, OOP <: Union{Val{true}, Val{false}}, IProbDu0Map,
    }
    """
    Nonlinear-style SciML problem solved, or directly evaluated for trivial
    initialization, to produce initialization values.
    """
    initializeprob::IProb
    """
    Optional callable that synchronizes `initializeprob` with the current value
    provider before solving. It is called as
    `update_initializeprob!(initializeprob, value_provider)`.

    If `is_update_oop === Val(false)`, the callable is expected to mutate
    `initializeprob`. If `is_update_oop === Val(true)`, it must return the
    updated initialization problem. If this field is `nothing`, the stored
    `initializeprob` is used as-is.
    """
    update_initializeprob!::UIProb
    """
    Optional callable that maps the solution of `initializeprob` to the state
    object of the original problem. It is called as
    `initializeprobmap(nlsol)`. If this field is `nothing`, the existing state
    from the value provider is retained.
    """
    initializeprobmap::IProbMap
    """
    Optional callable that maps the solution of `initializeprob` to the
    parameter object of the original problem. It is called as
    `initializeprobpmap(value_provider, nlsol)`. If this field is `nothing`, the
    existing parameter object from the value provider is retained.
    """
    initializeprobpmap::IProbPmap
    """
    Additional metadata owned by the package that created the initialization
    problem.
    """
    metadata::M
    """
    Flag declaring whether `update_initializeprob!` mutates `initializeprob` or
    returns an updated problem. Use `Val(false)` for in-place updates and
    `Val(true)` for out-of-place updates.
    """
    is_update_oop::OOP
    """
    Optional callable `initializeprob_du0map(nlsol)` that maps the solution of
    `initializeprob` to the initial derivative of the original problem.
    """
    initializeprob_du0map::IProbDu0Map

    function OverrideInitData(
            initprob::I, update_initprob!::J, initprobmap::K,
            initprobpmap::L, metadata::M, is_update_oop::O, initprob_du0map::D = nothing
        ) where {I, J, K, L, M, O, D}
        @assert initprob isa
            Union{
            SCCNonlinearProblem, ImmutableNonlinearProblem,
            NonlinearProblem, NonlinearLeastSquaresProblem,
            HomotopyProblem,
        }
        return new{I, J, K, L, M, O, D}(
            initprob, update_initprob!, initprobmap, initprobpmap, metadata, is_update_oop,
            initprob_du0map
        )
    end
end

function OverrideInitData(
        initprob, update_initprob!, initprobmap, initprobpmap;
        metadata = nothing, is_update_oop = Val(false), initializeprob_du0map = nothing
    )
    return OverrideInitData(
        initprob, update_initprob!, initprobmap, initprobpmap, metadata, is_update_oop,
        initializeprob_du0map
    )
end

"""
    get_initial_values(prob, valp, f, alg, isinplace; kwargs...)

Return `(u0, p, success)` by default for the requested initialization algorithm.

Solver packages call this hook when an initialized problem or integrator needs
consistent initial state and parameter values before stepping or solving.
`prob` is used for dispatch and problem-family-specific checks. `valp` is the
current non-timeseries value provider, usually a problem or integrator, from
which `state_values`, `parameter_values`, and `current_time` can be read. `f` is
the SciMLFunction associated with `prob`, `alg` is the initialization algorithm,
and `isinplace` is `Val(true)` when the value provider and SciMLFunction follow
the in-place convention.

Methods normally return the initialized state object, the initialized parameter
object, and a boolean indicating whether initialization succeeded. Keyword
arguments are algorithm-specific: `CheckInit` requires an `abstol` for residual
checks, while `OverrideInit` can require a NonlinearSolve algorithm and
tolerances unless the stored [`OverrideInitData`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Init_Solve/) represents a trivial
initialization problem.

For `OverrideInit`, pass `return_du0 = true` to receive `(du0, u0, p, success)`.
The first element is `nothing` when initialization data or its derivative map is absent.
"""
function get_initial_values end

struct CheckInitFailureError <: Exception
    normresid::Any
    abstol::Any
    isdae::Bool
end

function Base.showerror(io::IO, e::CheckInitFailureError)
    print(
        io,
        """
        DAE initialization failed: your u0 did not satisfy the initialization requirements, \
        normresid = $(e.normresid) > abstol = $(e.abstol).
        """
    )

    return if e.isdae
        print(
            io,
            """
            If you wish for the system to automatically change the algebraic variables to \
            satisfy the algebraic constraints, please pass `initializealg = BrownFullBasicInit()` \
            to solve (this option will require `using OrdinaryDiffEqNonlinearSolve`). If you \
            wish to perform an initialization on the complete u0, please pass \
            `initializealg = ShampineCollocationInit()` to `solve`. Note that initialization \
            can be a very difficult process for DAEs and in many cases can be numerically \
            intractable without symbolic manipulation of the system. For an automated \
            system that will generate numerically stable initializations, see \
            ModelingToolkit.jl structural simplification for more details.
            """
        )
    end
end

struct OverrideInitMissingAlgorithm <: Exception end

function Base.showerror(io::IO, e::OverrideInitMissingAlgorithm)
    return print(
        io,
        "OverrideInit specified but no NonlinearSolve.jl algorithm provided. Provide an algorithm via the `nlsolve_alg` keyword argument to `get_initial_values`."
    )
end

struct OverrideInitNoTolerance <: Exception
    tolerance::Symbol
end

function Base.showerror(io::IO, e::OverrideInitNoTolerance)
    return print(
        io,
        "Tolerances were not provided to `OverrideInit`. `$(e.tolerance)` must be provided as a keyword argument to `get_initial_values` or as a keyword argument to the `OverrideInit` constructor."
    )
end

"""
Utility function to evaluate the RHS, using the integrator's `tmp_cache` if
it is in-place or simply calling the function if not.
"""
function _evaluate_f(integrator, f, isinplace::Val{true}, args...)
    tmp = first(get_tmp_cache(integrator))
    f(tmp, args...)
    return tmp
end

function _evaluate_f(integrator, f, isinplace::Val{false}, args...)
    return f(args...)
end

"""
Utility function to evaluate the RHS, adding extra arguments (such as history function for
DDEs) wherever necessary.
"""
function evaluate_f(integrator::DEIntegrator, prob, f, isinplace, u, p, t)
    return _evaluate_f(integrator, f, isinplace, u, p, t)
end

function evaluate_f(
        integrator::DEIntegrator, prob::AbstractDAEProblem, f, isinplace, u, p, t
    )
    return _evaluate_f(integrator, f, isinplace, integrator.du, u, p, t)
end

function evaluate_f(
        integrator::AbstractDDEIntegrator, prob::AbstractDDEProblem, f, isinplace, u, p, t
    )
    return _evaluate_f(integrator, f, isinplace, u, get_history_function(integrator), p, t)
end

function evaluate_f(
        integrator::AbstractSDDEIntegrator,
        prob::AbstractSDDEProblem, f, isinplace, u, p, t
    )
    return _evaluate_f(integrator, f, isinplace, u, get_history_function(integrator), p, t)
end

"""
    $(TYPEDSIGNATURES)

A utility function equivalent to `Base.vec` but also handles `Number` and
`AbstractSciMLScalarOperator`.
"""
_vec(v) = vec(v)
_vec(v::Number) = v
_vec(v::SciMLOperators.AbstractSciMLScalarOperator) = v
_vec(v::AbstractVector) = v

# Check residual against abstol. Scalar abstol uses the usual scalar residual
# norm; array abstol uses a weighted residual (componentwise / abstol) so vector
# tolerances do not MethodError on `normresid > abstol` (OrdinaryDiffEq #1214).
# Some device backends store data in host memory but launch kernels for
# broadcast/reduce, which a kernel-less backend (e.g. 32-bit POCL) cannot run.
# Such a backend opts in to a bulk host copy (`Array(x)`, i.e. memcpy) for the
# CheckInit mask/norm: `_checkinit_materialize_host` is `false` by default and
# `true` only for the opted-in backend, in its extension. The opt-in is
# backend-specific on purpose: `ArrayInterface.fast_scalar_indexing` being
# `false` (e.g. for Tracker) says nothing about host transfer, and must not
# force an `Array` copy, which would sever tracked values.
_checkinit_materialize_host(::Any) = false
@inline _checkinit_host_copy(x) =
    _checkinit_materialize_host(typeof(x)) ? Array(x) : x
@inline function _checkinit_normresid(resid, integrator, t)
    if isdefined(integrator.opts, :internalnorm)
        # A user norm always dispatches on the original residual, never a host copy.
        return integrator.opts.internalnorm(resid, t)
    end
    return norm(_checkinit_host_copy(resid))
end
@inline function exceeds_checkinit_abstol(resid, abstol::Number, integrator, t)
    return _checkinit_normresid(resid, integrator, t) > abstol
end
@inline function exceeds_checkinit_abstol(resid, abstol, integrator, t)
    if isdefined(integrator.opts, :internalnorm)
        if resid isa AbstractArray && _checkinit_materialize_host(typeof(resid))
            # Keep the callback dispatch on the device residual without launching
            # a kernel for `./`: divide the host copies, restore the device type.
            weighted = ArrayInterface.restructure(
                resid, Array(resid) ./ _checkinit_host_copy(abstol)
            )
        else
            weighted = resid ./ abstol
        end
        return integrator.opts.internalnorm(weighted, t) > 1
    end
    weighted = _checkinit_host_copy(resid) ./ _checkinit_host_copy(abstol)
    return norm(weighted) > 1
end

function _checkinit_algebraic_rows(M)
    M == I && return nothing
    any(x -> all(iszero, x), eachcol(M)) || return nothing
    rows = [all(iszero, x) for x in eachrow(M)]
    return any(rows) ? rows : nothing
end

function _checkinit_algebraic_rows(M::LinearAlgebra.Diagonal)
    d = parent(M)
    if !_checkinit_materialize_host(typeof(d))
        # CPU/sparse parent: original host map without a copy. Sparse `any`/`map`
        # account for implicit zeros without densifying the diagonal.
        return any(iszero, d) ? convert(Vector{Bool}, map(iszero, d)) : nothing
    end
    # Opted-in device parent: bulk host copy only (memcpy, no kernel for `any`/`map`).
    h = Array(d)
    return any(iszero, h) ? map(iszero, h) : nothing
end

"""
    $(TYPEDSIGNATURES)

Check if the algebraic constraints are satisfied, and error if they aren't. Returns
the `u0` and `p` as-is, and is always successful if it returns. Valid only for
`AbstractDEProblem` and `AbstractDAEProblem`. Requires a `DEIntegrator` as its second argument.

Keyword arguments:

  - `abstol`: The absolute value below which the norm of the residual of algebraic equations
    should lie. The norm function used is `integrator.opts.internalnorm` if present, and
    `LinearAlgebra.norm` if not.
"""
function get_initial_values(
        prob::AbstractDEProblem, integrator::DEIntegrator, f, alg::CheckInit,
        isinplace::Union{Val{true}, Val{false}}; abstol, kwargs...
    )
    u0 = state_values(integrator)
    p = parameter_values(integrator)
    t = current_time(integrator)
    M = f.mass_matrix

    algebraic_eqs = _checkinit_algebraic_rows(M)
    algebraic_eqs === nothing && return u0, p, true
    update_coefficients!(M, u0, p, t)
    tmp = evaluate_f(integrator, prob, f, isinplace, u0, p, t)
    if tmp isa AbstractArray && _checkinit_materialize_host(typeof(tmp))
        # Opted-in device residual without kernels for the mask: bulk-copy to
        # the host, mask there, and restore the original shape, so matrix norms
        # and matrix tolerances see the residual's dimensions. A user
        # `internalnorm` is dispatched on the device residual again.
        host = Array(tmp)
        masked = ArrayInterface.restructure(host, algebraic_eqs .* vec(host))
        if isdefined(integrator.opts, :internalnorm)
            masked = ArrayInterface.restructure(tmp, masked)
        end
        if exceeds_checkinit_abstol(masked, abstol, integrator, t)
            throw(CheckInitFailureError(_checkinit_normresid(masked, integrator, t), abstol, true))
        end
        return u0, p, true
    end
    tmp = ArrayInterface.restructure(tmp, algebraic_eqs .* _vec(tmp))

    if exceeds_checkinit_abstol(tmp, abstol, integrator, t)
        throw(CheckInitFailureError(_checkinit_normresid(tmp, integrator, t), abstol, true))
    end
    return u0, p, true
end

function get_initial_values(
        prob::AbstractDAEProblem, integrator::DEIntegrator, f, alg::CheckInit,
        isinplace::Union{Val{true}, Val{false}}; abstol, kwargs...
    )
    u0 = state_values(integrator)
    p = parameter_values(integrator)
    t = current_time(integrator)

    resid = evaluate_f(integrator, prob, f, isinplace, u0, p, t)

    if exceeds_checkinit_abstol(resid, abstol, integrator, t)
        throw(CheckInitFailureError(_checkinit_normresid(resid, integrator, t), abstol, false))
    end
    return u0, p, true
end

"""
    $(TYPEDSIGNATURES)

Solve a `NonlinearProblem`/`NonlinearLeastSquaresProblem` to obtain the initial `u0` and
`p`. Requires that `f` have the field `initialization_data` which is an `OverrideInitData`.
If the field is absent or the value is `nothing`, return `u0` and `p` successfully as-is.

The success value returned depends on the success of the nonlinear solve.

Keyword arguments:

  - `nlsolve_alg`: The NonlinearSolve.jl algorithm to use. If not provided, this function will
    throw an error.
  - `abstol`, `reltol`: The `abstol` (`reltol`) to use for the nonlinear solve. The value
    provided to the `OverrideInit` constructor takes priority over this keyword argument.
    If the former is `nothing`, this keyword argument will be used. If it is also not provided,
    an error will be thrown.
  - `return_du0`: If `true`, return `(du0, u0, p, success)`. The first element
    is `nothing` when initialization data or its derivative map is absent.
    Solver callers can install the mapped derivative after successful initialization.

All additional keyword arguments are forwarded to `solve`.

In case the initialization problem is trivial, `nlsolve_alg`, `abstol` and `reltol` are
not required. `solve` is also not called.
"""
function get_initial_values(
        prob, valp, f, alg::OverrideInit,
        iip::Union{Val{true}, Val{false}}; nlsolve_alg = nothing, abstol = nothing,
        reltol = nothing, return_du0 = false, kwargs...
    )
    u0 = state_values(valp)
    p = parameter_values(valp)

    if !has_initialization_data(f)
        return return_du0 ? (nothing, u0, p, true) : (u0, p, true)
    end

    initdata::OverrideInitData = f.initialization_data
    initprob = initdata.initializeprob

    if initdata.update_initializeprob! !== nothing
        if initdata.is_update_oop === Val(true)
            initprob = initdata.update_initializeprob!(initprob, valp)
        else
            initdata.update_initializeprob!(initprob, valp)
        end
    end

    if is_trivial_initialization(initdata)
        nlsol = initprob
        success = true
    else
        nlsolve_alg = something(nlsolve_alg, alg.nlsolve, Some(nothing))
        if alg.abstol !== nothing
            _abstol = alg.abstol
        elseif abstol !== nothing
            _abstol = abstol
        else
            throw(OverrideInitNoTolerance(:abstol))
        end
        if alg.reltol !== nothing
            _reltol = alg.reltol
        elseif reltol !== nothing
            _reltol = reltol
        else
            throw(OverrideInitNoTolerance(:reltol))
        end
        nlsol = solve(initprob, nlsolve_alg; abstol = _abstol, reltol = _reltol, kwargs...)

        success = if initprob isa NonlinearLeastSquaresProblem
            # Do not accept StalledSuccess as a solution
            # A good local minima is not a success
            resid = nlsol.resid
            normresid = norm(resid)
            SciMLBase.successful_retcode(nlsol) && normresid <= _abstol
        else
            SciMLBase.successful_retcode(nlsol)
        end
    end

    if initdata.initializeprobmap !== nothing
        u02 = initdata.initializeprobmap(nlsol)
    end
    if initdata.initializeprobpmap !== nothing
        p2 = initdata.initializeprobpmap(valp, nlsol)
    end

    # specifically needs to be written this way for Zygote
    # See https://github.com/SciML/ModelingToolkit.jl/pull/3585#issuecomment-2883919162
    u03 = isnothing(initdata.initializeprobmap) ? u0 : u02
    p3 = isnothing(initdata.initializeprobpmap) ? p : p2

    if return_du0
        du0 = isnothing(initdata.initializeprob_du0map) ? nothing : initdata.initializeprob_du0map(nlsol)
        return du0, u03, p3, success
    end

    return u03, p3, success
end

"""
    $(TYPEDSIGNATURES)

Do not run any initialization routine, and simply return the state and parameter values
stored in `integrator` successfully.
"""
function get_initial_values(prob, integrator, f, ::NoInit, iip; kwargs...)
    return state_values(integrator), parameter_values(integrator), true
end

is_trivial_initialization(::Nothing) = true

function is_trivial_initialization(initdata::OverrideInitData)
    return !(initdata.initializeprob isa Union{NonlinearLeastSquaresProblem, SCCNonlinearProblem{Nothing}}) &&
        state_values(initdata.initializeprob) === nothing
end

function is_trivial_initialization(f::AbstractSciMLFunction)
    return has_initialization_data(f) && is_trivial_initialization(f.initialization_data)
end

function is_trivial_initialization(prob::AbstractSciMLProblem)
    return is_trivial_initialization(prob.f)
end

@enum DETERMINED_STATUS OVERDETERMINED FULLY_DETERMINED UNDERDETERMINED

function initialization_status(prob::AbstractSciMLProblem)
    has_initialization_data(prob.f) || return nothing

    iprob = prob.f.initialization_data.initializeprob
    isnothing(prob) && return nothing

    iu0 = state_values(iprob)
    nunknowns = iu0 === nothing ? 0 : length(iu0)
    neqs = if __has_resid_prototype(iprob.f) && iprob.f.resid_prototype !== nothing
        length(iprob.f.resid_prototype)
    else
        nunknowns
    end

    if neqs > nunknowns
        return OVERDETERMINED
    elseif neqs < nunknowns
        return UNDERDETERMINED
    else
        return FULLY_DETERMINED
    end
end

"""
    is_overdetermined_initialization(prob) -> Bool

Return whether `prob` carries an initialization problem with more residual equations
than unknown initial values.

# Arguments

  - `prob`: A SciML problem whose function may carry initialization metadata.

# Returns

`true` when the initialization problem is overdetermined, and `false` when it is
fully determined, underdetermined, or absent.

# Developer Interface

Solver and sensitivity packages use this predicate to select initialization behavior
without depending on SciMLBase's internal status enum. Implementations must query the
problem's initialization metadata rather than caching the result across `remake` or
parameter updates.
"""
is_overdetermined_initialization(prob::AbstractSciMLProblem) =
    initialization_status(prob) === OVERDETERMINED
