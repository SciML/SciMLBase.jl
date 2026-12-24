"""
    isautodifferentiable(alg::AbstractDEAlgorithm)

Trait declaring whether direct automatic differentiation through a solver is
supported.

Return `true` only when the algorithm implementation is generic enough that AD
systems such as ForwardDiff.jl, ReverseDiff.jl, or source-to-source AD can
differentiate the solver itself. Wrapped foreign solvers and solvers that use
non-differentiable mutation, callbacks, or external state should keep the
default and instead rely on sensitivity algorithms or problem-level derivative
interfaces.

The default is `false`.
"""
isautodifferentiable(alg::AbstractSciMLAlgorithm) = false

"""
    forwarddiffs_model(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm calls the user model with ForwardDiff dual
numbers in the state or parameter arguments.

Return `true` when the solver internally uses ForwardDiff.jl on the model
function, for example to build Jacobians or local linearizations. Function
wrapping and specialization code uses this information to prepare callable
variants that accept dual-number inputs. Algorithms that never dualize the
model through ForwardDiff should keep the default.

The default is `false`.
"""
forwarddiffs_model(alg::AbstractSciMLAlgorithm) = false

"""
    forwarddiffs_model_time(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm applies ForwardDiff to the model time
argument.

Return `true` when the solver may call the model as `f(u, p, t)` with `t` as a
ForwardDiff dual number. This is separate from [`forwarddiffs_model`](@ref)
because some methods differentiate only with respect to state or parameters,
while methods such as Rosenbrock-family ODE solvers may also differentiate with
respect to time.

The default is `false`.
"""
forwarddiffs_model_time(alg::AbstractSciMLAlgorithm) = false

"""
    forwarddiff_chunksize(alg::AbstractSciMLAlgorithm)

Trait declaring the ForwardDiff chunk size used by the algorithm when calling
the model with `ForwardDiff.Dual` numbers.

Returns a `Val{N}()`: `Val(0)` means unspecified (the framework will choose
a default, typically 1 for FunctionWrapper compatibility). `Val(N)` for any
positive integer `N` means the algorithm will use chunk size `N`.

This is used by DiffEqBase to compile FunctionWrapper variants with matching
Dual number chunk sizes, avoiding `NoFunctionWrapperFoundError`.

Defaults to `Val(0)` (unspecified).
"""
forwarddiff_chunksize(alg::AbstractSciMLAlgorithm) = Val(0)

"""
    allows_arbitrary_number_types(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm supports nonstandard numeric scalar types.

Algorithms that return `true` should be implemented generically enough to work
with SciML-compatible state, parameter, and time number types beyond standard
floating-point and complex floating-point types, subject to the additional rules
in the [SciML container and number interface](https://docs.sciml.ai/SciMLBase/stable/interfaces/Array_and_Number/). Wrapped
C/Fortran solvers and algorithms that assume a concrete floating-point storage
format usually cannot support this and should keep the default.

The default is `false`.
"""
allows_arbitrary_number_types(alg::AbstractSciMLAlgorithm) = false

"""
    allowscomplex(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm supports complex-valued states.

Return `true` when the solver can accept complex entries in the problem state
and all internal linear algebra, error estimates, caches, and callbacks used by
the algorithm preserve complex values correctly. Algorithms that require real
states should keep the default.

The default is `false`.
"""
allowscomplex(alg::AbstractSciMLAlgorithm) = false

"""
    isadaptive(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm uses adaptive stepping or adaptive work.

Return `true` when the algorithm may vary step sizes, iteration counts, or other
internal work based on local error estimates or runtime convergence behavior.
Return `false` for fixed-work algorithms with a quasi-static compute graph.
Callers use this trait when deciding which keyword defaults and differentiable
execution strategies are appropriate.

The default is `true`, which is conservative for differential equation solvers.
"""
isadaptive(alg::AbstractDEAlgorithm) = true
# Default to assuming adaptive, safer error("Adaptivity algorithm trait not set.")

"""
    isdiscrete(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm supports discrete-valued states.

Return `true` when the solver can advance states whose entries are not elements
of a continuous scalar field, such as integers or categorical encodings.
Continuous numerical integrators should keep the default.

The default is `false`.
"""
isdiscrete(alg::AbstractDEAlgorithm) = false

"""
    has_global_error(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm computes an estimate of the global
(accumulated) error of the solution.

Return `true` when the solver or solver wrapper populates the `global_error`
field of the solution with a per-time-point estimate of the global error (the
difference between the numerical and true solutions), rather than only
controlling the local error of each step. When `true`, the solution's
`global_error` is an array matching `u`; when `false` (the default) it is
`nothing`.

The default is `false`.
"""
has_global_error(alg::AbstractSciMLAlgorithm) = false

"""
    has_lazy_interpolation(alg::AbstractDEAlgorithm)

Trait declaring whether an algorithm constructs solution interpolation lazily.

Return `true` when dense-output interpolation is computed on demand from saved
solver data rather than fully materialized during the solve. Solution and save
handling code can use this to avoid assuming that interpolation coefficients are
eagerly available at solve completion.

The default is `false`.
"""
has_lazy_interpolation(alg::AbstractDEAlgorithm) = false
"""
    allowsbounds(opt)

Trait declaring whether an optimization algorithm supports finite box bounds.

Return `true` when the solver can use the `lb` and `ub` fields of an
`OptimizationProblem`. Return `false` when the solver does not accept bound
constraints and callers should reject or ignore nontrivial bounds before
dispatching to the solver. This trait describes support for variable bounds,
not nonlinear constraints from `OptimizationFunction.cons`.

The default is `false`.
"""
allowsbounds(opt) = false

"""
    requiresbounds(opt)

Trait declaring whether an optimization algorithm requires box bounds.

Return `true` when the solver interface is only valid for problems that provide
`lb` and `ub` bounds. Algorithms that merely support optional bounds should
override [`allowsbounds`](@ref) and keep this trait `false`.

The default is `false`.
"""
requiresbounds(opt) = false

"""
    allowsconstraints(opt)

Trait declaring whether an optimization algorithm supports nonlinear constraints.

Return `true` when the solver can use the `cons` callback stored in an
`OptimizationFunction` together with `lcons` and `ucons` from the
`OptimizationProblem`. This trait does not describe box-bound support; use
[`allowsbounds`](@ref) for `lb` and `ub`.

The default is `false`.
"""
allowsconstraints(opt) = false

"""
    requiresconstraints(opt)

Trait declaring whether an optimization algorithm requires nonlinear constraints.

Return `true` when the solver interface is meaningful only for constrained
problems with an `OptimizationFunction.cons` callback and matching constraint
bounds. Algorithms that support both constrained and unconstrained problems
should return `false`.

The default is `false`.
"""
requiresconstraints(opt) = false

"""
    requiresgradient(opt)

Trait declaring whether an optimization algorithm requires objective gradients.

Return `true` when solver setup must obtain a gradient callback for the
objective, either supplied manually on `OptimizationFunction` or generated by
the selected AD backend during function instantiation. Algorithms that can run
with objective values only should keep the default.

The default is `false`.
"""
requiresgradient(opt) = false

"""
    allowsfg(opt)

Trait declaring whether an optimization algorithm can use combined objective and
gradient evaluation.

Return `true` when the solver can consume a callback that computes the objective
value and gradient in one evaluation. Function-instantiation code can use this
to preserve or generate an efficient `fg`-style callback instead of separate
objective and gradient calls.

The default is `false`.
"""
allowsfg(opt) = false

"""
    requireshessian(opt)

Trait declaring whether an optimization algorithm requires an objective Hessian.

Return `true` when solver setup must obtain a Hessian callback for the
objective, either supplied manually on `OptimizationFunction` or generated by
the selected AD backend. Algorithms that can run without second derivatives
should keep the default.

The default is `false`.
"""
requireshessian(opt) = false

"""
    allowsfgh(opt)

Trait declaring whether an optimization algorithm can use combined objective,
gradient, and Hessian evaluation.

Return `true` when the solver can consume a callback that computes the objective
value, gradient, and Hessian in one evaluation. Function-instantiation code can
use this to preserve or generate an efficient `fgh`-style callback.

The default is `false`.
"""
allowsfgh(opt) = false

"""
    requiresconsjac(opt)

Trait declaring whether an optimization algorithm requires a constraint
Jacobian.

Return `true` when constrained solver setup must obtain `cons_j`, the Jacobian
of `OptimizationFunction.cons` with respect to the optimization state. The
callback may be supplied manually or generated by an AD backend during function
instantiation.

The default is `false`.
"""
requiresconsjac(opt) = false

"""
    allowsconsjvp(opt)

Trait declaring whether an optimization algorithm can use constraint
Jacobian-vector products when they are cheap.

Return `true` when the solver can consume `cons_jvp`, a callback applying the
constraint Jacobian to a vector, but has its own fallback (typically through
`cons_j`) when none is provided. Function-instantiation code should then only
provide `cons_jvp` when it does not materialize the full Jacobian: a
user-supplied `cons_jvp`, or one generated by an AD backend with a native
forward mode. Solvers that call `cons_jvp` unconditionally should declare
[`requiresconsjvp`](@ref) instead.

The default is `false`.
"""
allowsconsjvp(opt) = false

"""
    requiresconsjvp(opt)

Trait declaring whether an optimization algorithm requires constraint
Jacobian-vector products.

Return `true` when constrained solver setup must obtain `cons_jvp`, even when
the only way to build it is through the full constraint Jacobian (for example
from a user-supplied `cons_j`, or with an AD backend that has no native forward
mode). A solver declaring it should also declare [`allowsconsjvp`](@ref).

The default is `false`.
"""
requiresconsjvp(opt) = false

"""
    allowsconsvjp(opt)

Trait declaring whether an optimization algorithm can use constraint
vector-Jacobian products when they are cheap.

Return `true` when the solver can consume `cons_vjp`, a callback applying the
adjoint action of the constraint Jacobian, but has its own fallback (typically
through `cons_j`) when none is provided. Function-instantiation code should then
only provide `cons_vjp` when it does not materialize the full Jacobian: a
user-supplied `cons_vjp`, or one generated by an AD backend with a native
reverse mode. Solvers that call `cons_vjp` unconditionally should declare
[`requiresconsvjp`](@ref) instead.

The default is `false`.
"""
allowsconsvjp(opt) = false

"""
    requiresconsvjp(opt)

Trait declaring whether an optimization algorithm requires constraint
vector-Jacobian products.

Return `true` when constrained solver setup must obtain `cons_vjp`, even when
the only way to build it is through the full constraint Jacobian (for example
from a user-supplied `cons_j`, or with an AD backend that has no native reverse
mode). A solver declaring it should also declare [`allowsconsvjp`](@ref).

The default is `false`.
"""
requiresconsvjp(opt) = false

"""
    requiresconshess(opt)

Trait declaring whether an optimization algorithm requires constraint Hessians.

Return `true` when constrained solver setup must obtain `cons_h`, the Hessian
information for the nonlinear constraints in `OptimizationFunction.cons`.
Algorithms that instead use the Hessian of the Lagrangian should override
[`requireslagh`](@ref).

The default is `false`.
"""
requiresconshess(opt) = false

"""
    requireslagh(opt)

Trait declaring whether an optimization algorithm requires a Lagrangian Hessian.

Return `true` when solver setup must obtain `lag_h`, the Hessian of the
Lagrangian combining the objective, constraint multipliers, and any solver
scaling arguments expected by the backend. This is distinct from requiring
separate objective and constraint Hessians.

The default is `false`.
"""
requireslagh(opt) = false

"""
    allowscallback(opt)

Trait declaring whether an optimization algorithm supports solve callbacks.

Return `true` when the solver can accept the `callback` keyword for an
`OptimizationProblem` solve. Return `false` for solver backends where callbacks
cannot be represented or would be silently ignored.

The default is `true`.
"""
allowscallback(opt) = true

"""
    alg_order(alg)

Return the theoretical convergence order of an ODE algorithm.

For fixed-order methods this is the method order. For variable-order or
adaptive-order methods, return the maximum order the algorithm can use. Solver
packages should override this trait for algorithms where the order is part of
the public method contract.
"""
function alg_order(alg::AbstractODEAlgorithm)
    error("Order is not defined for this algorithm")
end

"""
    allows_non_wiener_noise(alg::AbstractSDEAlgorithm)

Trait declaring whether an SDE algorithm supports non-Wiener noise processes.

Return `true` when the algorithm can use an `AbstractNoiseProcess` that is not a
standard Wiener process. Algorithms that rely on Brownian increments, Levy area
approximations, or adaptivity assumptions specific to Wiener noise should keep
the default.

The default is `false`.
"""
allows_non_wiener_noise(alg::AbstractSDEAlgorithm) = false

"""
    requires_additive_noise(alg::AbstractSDEAlgorithm)

Trait declaring whether an SDE algorithm requires additive noise.

Return `true` when the algorithm is valid only for noise functions that do not
depend on the state `u`. Algorithms that support multiplicative noise should
keep the default.

The default is `false`.
"""
requires_additive_noise(alg::AbstractSDEAlgorithm) = false

"""
    AlgorithmInterpretation

Stochastic integral interpretation implemented by an SDE algorithm.

The two values are [`AlgorithmInterpretation.Ito`](@ref) and
[`AlgorithmInterpretation.Stratonovich`](@ref). For multiplicative noise these
interpretations generally define different solutions and different statistics;
they coincide for additive noise because the diffusion does not depend on the
state.

Concrete SDE algorithms report their interpretation through
[`alg_interpretation`](@ref). Problem transformations, sensitivity methods, and
solver-selection code should query that trait instead of inferring the
interpretation from an algorithm name.
"""
EnumX.@enumx AlgorithmInterpretation begin
    """
        AlgorithmInterpretation.Ito

    Itô interpretation, defined by non-anticipating stochastic sums whose
    diffusion coefficient is evaluated at the left endpoint of each interval.

    Itô integrals are adapted to the information available before each noise
    increment. Nonlinear changes of variables follow Itô's formula and include
    the quadratic-variation correction term.
    """
    Ito

    """
        AlgorithmInterpretation.Stratonovich

    Stratonovich interpretation, defined by symmetric or midpoint stochastic
    sums.

    Stratonovich integrals obey the ordinary chain rule. For multiplicative noise,
    converting an SDE between Stratonovich and Itô form requires a drift correction;
    changing only the algorithm interpretation without transforming the drift
    generally changes the mathematical problem.
    """
    Stratonovich
end

"""
    alg_interpretation(alg)

Return the [`AlgorithmInterpretation`](@ref) implemented by `alg`.

Concrete SDE algorithms must return either `AlgorithmInterpretation.Ito` or
`AlgorithmInterpretation.Stratonovich`. Itô methods approximate non-anticipating
left-endpoint stochastic sums, while Stratonovich methods approximate symmetric
or midpoint sums. There is deliberately no default for arbitrary SciML
algorithms: omitting the trait is an error because silently choosing an
interpretation can change the mathematical solution.

Algorithms parameterized by an interpretation should return the selected marker;
algorithms with a fixed interpretation should define a method for their concrete
type. Downstream code uses this trait for solver selection, drift transformations,
and stochastic sensitivity equations. The distinction affects multiplicative
noise; additive-noise equations have the same solution under both interpretations.
"""
function alg_interpretation(alg::AbstractSciMLAlgorithm)
    error("Algorithm interpretation is not defined for this algorithm. It can be either `AlgorithmInterpretation.Ito` or `AlgorithmInterpretation.Stratonovich`")
end

"""
    $(TYPEDSIGNATURES)

Trait declaring whether an ODE algorithm supports late-bound `tstops`.

Return `true` when the solver can accept `tstops` as a function
`tstops(p, tspan)` and evaluate it after problem initialization has finalized
the parameters and time span. Algorithms that require concrete time-stop values
before initialization should keep the default.

The default is `false`.
"""
allows_late_binding_tstops(alg::AbstractODEAlgorithm) = false

"""
    $(TYPEDSIGNATURES)

Deprecated trait for whether an optimization algorithm supports the `init`
interface.

Use [`has_init`](@ref) and [`has_step`](@ref) for new code. This compatibility
trait remains for older optimization solver integrations that queried cache
support through an optimization-specific name.

The default is `false`.
"""
supports_opt_cache_interface(alg) = false

"""
    $(TYPEDSIGNATURES)

Trait declaring whether `alg` supports the caching/iterator interface through
`init(prob, alg; kwargs...)`.

Algorithms that return `true` should provide an `init`/`__init` path that
constructs an object which can later be advanced or finished with `solve!`.
Returning `false` means users should call `solve` directly, or that the package
has not exposed a reusable cache for this algorithm. The default is `false`.
"""
has_init(a) = false

"""
    $(TYPEDSIGNATURES)

Trait declaring whether an initialized object for `alg` supports direct
advancement through `step!`.

Algorithms that return `true` should have an `init` path whose returned iterator
or integrator can be advanced by `step!`. This is stronger than supporting
`solve!`: a cached solver may be finishable with `solve!` without exposing
manual stepping. See the init/solve interface documentation for the solver-side
contract. The default is `false`.
"""
has_step(a) = false

"""
    supports_solve_rng(prob, alg) -> Bool

Return whether the selected problem/algorithm path accepts
`solve(prob, alg; rng)` and uses that RNG to initialize its stochastic state.

Pass `alg = nothing` to query support for the default solver-selection path
(i.e., `solve(prob; rng)`). The trait is defined on the pair because RNG
support can depend on both the problem family and the concrete solver.

Ensemble solvers use a `true` result to pass an independently seeded RNG to each
trajectory. A solver that returns `true` must consume the supplied RNG rather
than silently falling back to global randomness. The conservative default is
`false`.
"""
supports_solve_rng(::AbstractSciMLProblem, alg) = false
supports_solve_rng(prob, alg) = false  # fallback for non-problem types (e.g., Vector of problems)

"""
    AbstractAlgSpec

Abstract supertype for domain-specific declarative solver metadata specifications returned by
[`alg_spec`](@ref). Each problem domain (ODEs, nonlinear systems, optimization, linear
solvers, etc.) defines a concrete subtype with validated domain fields so downstream
tooling can inspect and dispatch on typed specifications without schema drift.
"""
abstract type AbstractAlgSpec end

const _VALID_SPEC_COVERAGES = (:core, :recommended, :comprehensive)

struct _AlgSpecInternal end

function _spec_symbols(x)
    x === nothing && return ()
    return Tuple(Symbol(v) for v in x)
end

function _check_spec_coverage(coverage::Symbol)
    coverage in _VALID_SPEC_COVERAGES && return coverage
    throw(
        ArgumentError(
            "Invalid alg_spec coverage :$(coverage); expected one of $(_VALID_SPEC_COVERAGES)."
        )
    )
end

"""
    _spec_kwarg_deprecations(::Type{<:AbstractAlgSpec}) -> NamedTuple

Internal hook returning deprecated/renamed keyword mappings for a spec constructor.
Each entry maps `old_kw => (; target, transform, message)` where `target::Union{Nothing, Symbol}`
names the replacement keyword (or `nothing` for a retired keyword that is ignored with a
deprecation warning).
"""
_spec_kwarg_deprecations(::Type{<:AbstractAlgSpec}) = NamedTuple()

"""
    _spec_field_deprecations(::Type{<:AbstractAlgSpec}) -> NamedTuple

Internal hook returning deprecated/renamed property mappings for `Base.getproperty` on a
spec struct. Each entry maps `old_field => (; getter, message)`.
"""
_spec_field_deprecations(::Type{<:AbstractAlgSpec}) = NamedTuple()

function _resolve_spec_kwargs(
        ::Type{T}, valid_keys::Tuple{Vararg{Symbol}}, raw_kwargs,
    ) where {T <: AbstractAlgSpec}
    deps = _spec_kwarg_deprecations(T)
    has_dep = false
    unknown = Symbol[]
    for k in keys(raw_kwargs)
        if k in valid_keys
            continue
        elseif haskey(deps, k)
            has_dep = true
        else
            push!(unknown, k)
        end
    end
    if !isempty(unknown)
        throw(
            ArgumentError(
                "Unsupported keyword argument(s) $(Tuple(unknown)) for $(nameof(T)); " *
                    "pass non-schema metadata via `extra = (; ...)`."
            )
        )
    end
    has_dep || return raw_kwargs
    resolved = Dict{Symbol, Any}()
    for (k, v) in pairs(raw_kwargs)
        k in valid_keys && (resolved[k] = v)
    end
    for (k, v) in pairs(raw_kwargs)
        k in valid_keys && continue
        entry = deps[k]
        Base.depwarn(entry.message, nameof(T))
        target = entry.target
        if target !== nothing && !haskey(resolved, target)
            resolved[target] = entry.transform(v)
        end
    end
    return NamedTuple(resolved)
end

function Base.getproperty(spec::AbstractAlgSpec, name::Symbol)
    hasfield(typeof(spec), name) && return getfield(spec, name)
    deps = _spec_field_deprecations(typeof(spec))
    if haskey(deps, name)
        entry = deps[name]
        Base.depwarn(entry.message, :getproperty)
        return entry.getter(spec)
    end
    extra = getfield(spec, :extra)
    haskey(extra, name) && return extra[name]
    return getfield(spec, name)
end

function Base.propertynames(spec::AbstractAlgSpec, private::Bool = false)
    fnames = fieldnames(typeof(spec))
    extra = getfield(spec, :extra)
    isempty(extra) && return fnames
    extra_only = Tuple(k for k in keys(extra) if !(k in fnames))
    return isempty(extra_only) ? fnames : (fnames..., extra_only...)
end

function _spec_field_tuple(a::T) where {T <: AbstractAlgSpec}
    return ntuple(i -> getfield(a, i), Val(fieldcount(T)))
end

function Base.:(==)(a::T, b::T) where {T <: AbstractAlgSpec}
    return _spec_field_tuple(a) == _spec_field_tuple(b)
end

function Base.isequal(a::T, b::T) where {T <: AbstractAlgSpec}
    return isequal(_spec_field_tuple(a), _spec_field_tuple(b))
end

function Base.hash(a::T, h::UInt) where {T <: AbstractAlgSpec}
    return hash(_spec_field_tuple(a), hash(T, h))
end

"""
    ODEAlgSpec(; id, name = String(id), provider = nothing, families = (),
        domains = (:nonstiff,), coverage = :recommended, roles = (), tags = (),
        dense = true, inplace = true, static = false, autodiff = nothing,
        mass_matrix = nothing, kwargs = NamedTuple(), constructor = nothing,
        applicable = nothing, extra = NamedTuple())

Declarative metadata specification (`<: AbstractAlgSpec`) for ODE solver algorithms
(`AbstractODEAlgorithm`). Keyword-only construction is enforced so adding or reordering
fields remains non-breaking; non-schema metadata may be passed via `extra = (; ...)`.

Common fields shared across `AbstractAlgSpec` subtypes:
- `id::Symbol`: stable machine identifier (e.g. `:tsit5`, `:rodas5p`).
- `name::String`: display label (defaults to `String(id)`).
- `provider::Union{Nothing, Symbol}`: owning package/provider tag (e.g. `:ordinarydiffeq`,
  `:sundials`, `:odeinterface`). `nothing` lets downstream tooling infer it.
- `families::Tuple{Vararg{Symbol}}`: method families (e.g. `(:explicit_rk,)`, `(:bdf, :multistep)`).
- `domains::Tuple{Vararg{Symbol}}`: problem domains (e.g. `(:nonstiff,)`, `(:stiff,)`).
- `coverage::Symbol`: `:core`, `:recommended`, or `:comprehensive`.
- `roles::Tuple{Vararg{Symbol}}`: optional roles (e.g. `(:reference,)`).
- `tags::Tuple{Vararg{Symbol}}`: additional semantic tags (e.g. `(:simd, :rhs_calls_unavailable)`).
- `kwargs::NamedTuple`: default keyword arguments forwarded to the algorithm constructor.
- `constructor`: optional zero-argument factory `() -> alg` when default `T(; kwargs...)`
  is insufficient (e.g. `ARKODE(Sundials.Explicit(); ...)` or `SDC(sweeper = ...)`).
- `applicable`: optional predicate for runtime/problem applicability checks.
- `extra::NamedTuple`: optional non-schema metadata accessible via `spec.extra` or `spec.<key>` (declared schema fields take precedence on collision; colliding values remain accessible through `spec.extra.<key>`).

ODE-specific fields:
- `dense::Bool`: supports continuous/dense interpolation.
- `inplace::Bool`: supports in-place (`ODEProblem{true}`) ODE functions.
- `static::Bool`: supports `StaticArrays` out-of-place variants.
- `autodiff::Union{Nothing, Bool}`: `true` if the solver accepts `autodiff` (e.g. implicit/stiff),
  `false` if not, or `nothing` if unspecified.
- `mass_matrix::Union{Nothing, Bool}`: `true` if the solver supports mass matrices,
  `false` if not, or `nothing` if unspecified (inferred downstream; filter for declared
  support with `spec.mass_matrix === true`).
"""
struct ODEAlgSpec <: AbstractAlgSpec
    id::Symbol
    name::String
    provider::Union{Nothing, Symbol}
    families::Tuple{Vararg{Symbol}}
    domains::Tuple{Vararg{Symbol}}
    coverage::Symbol
    roles::Tuple{Vararg{Symbol}}
    tags::Tuple{Vararg{Symbol}}
    dense::Bool
    inplace::Bool
    static::Bool
    autodiff::Union{Nothing, Bool}
    mass_matrix::Union{Nothing, Bool}
    kwargs::NamedTuple
    constructor::Any
    applicable::Any
    extra::NamedTuple

    function ODEAlgSpec(
            ::_AlgSpecInternal, id::Symbol, name::String,
            provider::Union{Nothing, Symbol}, families::Tuple{Vararg{Symbol}},
            domains::Tuple{Vararg{Symbol}}, coverage::Symbol,
            roles::Tuple{Vararg{Symbol}}, tags::Tuple{Vararg{Symbol}},
            dense::Bool, inplace::Bool, static::Bool,
            autodiff::Union{Nothing, Bool}, mass_matrix::Union{Nothing, Bool},
            kwargs::NamedTuple, constructor, applicable, extra::NamedTuple,
        )
        return new(
            id, name, provider, families, domains, coverage, roles, tags,
            dense, inplace, static, autodiff, mass_matrix, kwargs, constructor,
            applicable, extra,
        )
    end
end

const _ODE_ALG_SPEC_KEYS = fieldnames(ODEAlgSpec)

function _build_ode_alg_spec(;
        id::Symbol,
        name::AbstractString = String(id),
        provider::Union{Nothing, Symbol} = nothing,
        families = (),
        domains = (:nonstiff,),
        coverage::Symbol = :recommended,
        roles = (),
        tags = (),
        dense::Bool = true,
        inplace::Bool = true,
        static::Bool = false,
        autodiff::Union{Nothing, Bool} = nothing,
        mass_matrix::Union{Nothing, Bool} = nothing,
        kwargs::NamedTuple = NamedTuple(),
        constructor = nothing,
        applicable = nothing,
        extra::NamedTuple = NamedTuple(),
    )
    return ODEAlgSpec(
        _AlgSpecInternal(),
        id, String(name), provider, _spec_symbols(families), _spec_symbols(domains),
        _check_spec_coverage(coverage), _spec_symbols(roles), _spec_symbols(tags),
        dense, inplace, static, autodiff, mass_matrix, kwargs, constructor, applicable,
        extra,
    )
end

function ODEAlgSpec(; kwargs...)
    resolved = _resolve_spec_kwargs(ODEAlgSpec, _ODE_ALG_SPEC_KEYS, kwargs)
    return _build_ode_alg_spec(; resolved...)
end

"""
    SDEAlgSpec(; id, name = String(id), provider = nothing, families = (),
        domains = (:nonstiff,), coverage = :recommended, roles = (), tags = (),
        dense = true, static = false, autodiff = nothing, noise_types = (:diagonal,),
        kwargs = NamedTuple(), constructor = nothing, applicable = nothing,
        extra = NamedTuple())

Declarative metadata specification (`<: AbstractAlgSpec`) for SDE solver algorithms
(`AbstractSDEAlgorithm`). Keyword-only construction is enforced.

- `noise_types::Tuple{Vararg{Symbol}}`: supported noise structures (e.g. `:diagonal`,
  `:additive`, `:commutative`, `:non_diagonal`, `:scalar`).
"""
struct SDEAlgSpec <: AbstractAlgSpec
    id::Symbol
    name::String
    provider::Union{Nothing, Symbol}
    families::Tuple{Vararg{Symbol}}
    domains::Tuple{Vararg{Symbol}}
    coverage::Symbol
    roles::Tuple{Vararg{Symbol}}
    tags::Tuple{Vararg{Symbol}}
    dense::Bool
    static::Bool
    autodiff::Union{Nothing, Bool}
    noise_types::Tuple{Vararg{Symbol}}
    kwargs::NamedTuple
    constructor::Any
    applicable::Any
    extra::NamedTuple

    function SDEAlgSpec(
            ::_AlgSpecInternal, id::Symbol, name::String,
            provider::Union{Nothing, Symbol}, families::Tuple{Vararg{Symbol}},
            domains::Tuple{Vararg{Symbol}}, coverage::Symbol,
            roles::Tuple{Vararg{Symbol}}, tags::Tuple{Vararg{Symbol}},
            dense::Bool, static::Bool, autodiff::Union{Nothing, Bool},
            noise_types::Tuple{Vararg{Symbol}}, kwargs::NamedTuple,
            constructor, applicable, extra::NamedTuple,
        )
        return new(
            id, name, provider, families, domains, coverage, roles, tags,
            dense, static, autodiff, noise_types, kwargs, constructor, applicable,
            extra,
        )
    end
end

const _SDE_ALG_SPEC_KEYS = fieldnames(SDEAlgSpec)

function _build_sde_alg_spec(;
        id::Symbol,
        name::AbstractString = String(id),
        provider::Union{Nothing, Symbol} = nothing,
        families = (),
        domains = (:nonstiff,),
        coverage::Symbol = :recommended,
        roles = (),
        tags = (),
        dense::Bool = true,
        static::Bool = false,
        autodiff::Union{Nothing, Bool} = nothing,
        noise_types = (:diagonal,),
        kwargs::NamedTuple = NamedTuple(),
        constructor = nothing,
        applicable = nothing,
        extra::NamedTuple = NamedTuple(),
    )
    return SDEAlgSpec(
        _AlgSpecInternal(),
        id, String(name), provider, _spec_symbols(families), _spec_symbols(domains),
        _check_spec_coverage(coverage), _spec_symbols(roles), _spec_symbols(tags),
        dense, static, autodiff, _spec_symbols(noise_types), kwargs, constructor,
        applicable, extra,
    )
end

function SDEAlgSpec(; kwargs...)
    resolved = _resolve_spec_kwargs(SDEAlgSpec, _SDE_ALG_SPEC_KEYS, kwargs)
    return _build_sde_alg_spec(; resolved...)
end

"""
    NonlinearAlgSpec(; id, name = String(id), provider = nothing, families = (),
        domains = (:nonlinear,), coverage = :recommended, roles = (), tags = (),
        nlls = false, bracketing = false, bounds = false, inplace = true,
        sparse_jac = false, krylov = false, static = false, autodiff = nothing,
        kwargs = NamedTuple(), constructor = nothing, applicable = nothing,
        extra = NamedTuple())

Declarative metadata specification (`<: AbstractAlgSpec`) for nonlinear solvers
(`AbstractNonlinearAlgorithm`). Keyword-only construction is enforced.

- `nlls::Bool`: supports `NonlinearLeastSquaresProblem`.
- `bracketing::Bool`: 1D bracketed interval rootfinder (`IntervalNonlinearProblem`).
- `bounds::Bool`: natively supports box bounds (`lb`/`ub`).
- `inplace::Bool`: supports in-place (`NonlinearProblem{true}`) residual functions.
- `sparse_jac::Bool`: supports sparse Jacobians.
- `krylov::Bool`: supports Jacobian-free / Krylov linear solvers.
- `static::Bool`: supports `StaticArrays` out-of-place problems.
- `autodiff::Union{Nothing, Bool}`: whether the solver accepts an `autodiff` keyword.
"""
struct NonlinearAlgSpec <: AbstractAlgSpec
    id::Symbol
    name::String
    provider::Union{Nothing, Symbol}
    families::Tuple{Vararg{Symbol}}
    domains::Tuple{Vararg{Symbol}}
    coverage::Symbol
    roles::Tuple{Vararg{Symbol}}
    tags::Tuple{Vararg{Symbol}}
    nlls::Bool
    bracketing::Bool
    bounds::Bool
    inplace::Bool
    sparse_jac::Bool
    krylov::Bool
    static::Bool
    autodiff::Union{Nothing, Bool}
    kwargs::NamedTuple
    constructor::Any
    applicable::Any
    extra::NamedTuple

    function NonlinearAlgSpec(
            ::_AlgSpecInternal, id::Symbol, name::String,
            provider::Union{Nothing, Symbol}, families::Tuple{Vararg{Symbol}},
            domains::Tuple{Vararg{Symbol}}, coverage::Symbol,
            roles::Tuple{Vararg{Symbol}}, tags::Tuple{Vararg{Symbol}},
            nlls::Bool, bracketing::Bool, bounds::Bool, inplace::Bool,
            sparse_jac::Bool, krylov::Bool, static::Bool,
            autodiff::Union{Nothing, Bool}, kwargs::NamedTuple,
            constructor, applicable, extra::NamedTuple,
        )
        return new(
            id, name, provider, families, domains, coverage, roles, tags,
            nlls, bracketing, bounds, inplace, sparse_jac, krylov, static,
            autodiff, kwargs, constructor, applicable, extra,
        )
    end
end

const _NONLINEAR_ALG_SPEC_KEYS = fieldnames(NonlinearAlgSpec)

function _build_nonlinear_alg_spec(;
        id::Symbol,
        name::AbstractString = String(id),
        provider::Union{Nothing, Symbol} = nothing,
        families = (),
        domains = (:nonlinear,),
        coverage::Symbol = :recommended,
        roles = (),
        tags = (),
        nlls::Bool = false,
        bracketing::Bool = false,
        bounds::Bool = false,
        inplace::Bool = true,
        sparse_jac::Bool = false,
        krylov::Bool = false,
        static::Bool = false,
        autodiff::Union{Nothing, Bool} = nothing,
        kwargs::NamedTuple = NamedTuple(),
        constructor = nothing,
        applicable = nothing,
        extra::NamedTuple = NamedTuple(),
    )
    return NonlinearAlgSpec(
        _AlgSpecInternal(),
        id, String(name), provider, _spec_symbols(families), _spec_symbols(domains),
        _check_spec_coverage(coverage), _spec_symbols(roles), _spec_symbols(tags),
        nlls, bracketing, bounds, inplace, sparse_jac, krylov, static, autodiff,
        kwargs, constructor, applicable, extra,
    )
end

function NonlinearAlgSpec(; kwargs...)
    resolved = _resolve_spec_kwargs(NonlinearAlgSpec, _NONLINEAR_ALG_SPEC_KEYS, kwargs)
    return _build_nonlinear_alg_spec(; resolved...)
end

"""
    OptimizationAlgSpec(; id, name = String(id), provider = nothing, families = (),
        domains = (:optimization,), coverage = :recommended, roles = (), tags = (),
        global_opt = false, derivative_free = false, stochastic = false,
        fixed_budget = false, kwargs = NamedTuple(), solve_kwargs = NamedTuple(),
        constructor = nothing, applicable = nothing, extra = NamedTuple())

Declarative metadata specification (`<: AbstractAlgSpec`) for optimization solvers.
Keyword-only construction is enforced.

- `global_opt::Bool`: global (rather than local) optimizer.
- `derivative_free::Bool`: zeroth-order / derivative-free method.
- `stochastic::Bool`: stochastic / population-based optimizer.
- `fixed_budget::Bool`: runs to a fixed iteration budget (`maxiters`) rather than
  stopping on a convergence criterion (e.g. `Optimisers.Adam`, `SimulatedAnnealing`).
- `solve_kwargs::NamedTuple`: default keyword arguments to pass to
  `solve(prob, alg; solve_kwargs...)` when required for standard operation (e.g. NLopt
  stopping tolerance or local sub-method).

Bounds, constraint, and derivative requirements are already captured by the existing
`allowsbounds`, `requiresbounds`, `allowsconstraints`, `requiresconstraints`,
`requiresgradient`, and `requireshessian` traits and are not duplicated here.
"""
struct OptimizationAlgSpec <: AbstractAlgSpec
    id::Symbol
    name::String
    provider::Union{Nothing, Symbol}
    families::Tuple{Vararg{Symbol}}
    domains::Tuple{Vararg{Symbol}}
    coverage::Symbol
    roles::Tuple{Vararg{Symbol}}
    tags::Tuple{Vararg{Symbol}}
    global_opt::Bool
    derivative_free::Bool
    stochastic::Bool
    fixed_budget::Bool
    kwargs::NamedTuple
    solve_kwargs::NamedTuple
    constructor::Any
    applicable::Any
    extra::NamedTuple

    function OptimizationAlgSpec(
            ::_AlgSpecInternal, id::Symbol, name::String,
            provider::Union{Nothing, Symbol}, families::Tuple{Vararg{Symbol}},
            domains::Tuple{Vararg{Symbol}}, coverage::Symbol,
            roles::Tuple{Vararg{Symbol}}, tags::Tuple{Vararg{Symbol}},
            global_opt::Bool, derivative_free::Bool, stochastic::Bool,
            fixed_budget::Bool, kwargs::NamedTuple, solve_kwargs::NamedTuple,
            constructor, applicable, extra::NamedTuple,
        )
        return new(
            id, name, provider, families, domains, coverage, roles, tags,
            global_opt, derivative_free, stochastic, fixed_budget, kwargs,
            solve_kwargs, constructor, applicable, extra,
        )
    end
end

const _OPTIMIZATION_ALG_SPEC_KEYS = fieldnames(OptimizationAlgSpec)

function _build_optimization_alg_spec(;
        id::Symbol,
        name::AbstractString = String(id),
        provider::Union{Nothing, Symbol} = nothing,
        families = (),
        domains = (:optimization,),
        coverage::Symbol = :recommended,
        roles = (),
        tags = (),
        global_opt::Bool = false,
        derivative_free::Bool = false,
        stochastic::Bool = false,
        fixed_budget::Bool = false,
        kwargs::NamedTuple = NamedTuple(),
        solve_kwargs::NamedTuple = NamedTuple(),
        constructor = nothing,
        applicable = nothing,
        extra::NamedTuple = NamedTuple(),
    )
    return OptimizationAlgSpec(
        _AlgSpecInternal(),
        id, String(name), provider, _spec_symbols(families), _spec_symbols(domains),
        _check_spec_coverage(coverage), _spec_symbols(roles), _spec_symbols(tags),
        global_opt, derivative_free, stochastic, fixed_budget, kwargs, solve_kwargs,
        constructor, applicable, extra,
    )
end

function OptimizationAlgSpec(; kwargs...)
    resolved = _resolve_spec_kwargs(OptimizationAlgSpec, _OPTIMIZATION_ALG_SPEC_KEYS, kwargs)
    return _build_optimization_alg_spec(; resolved...)
end

"""
    LinearAlgSpec(; id, name = String(id), provider = nothing, families = (),
        domains = (:linear,), coverage = :recommended, roles = (), tags = (),
        dense = false, sparse = false, iterative = false, spd_only = false,
        rectangular = false, gpu = false, distributed = false,
        kwargs = NamedTuple(), constructor = nothing, applicable = nothing,
        extra = NamedTuple())

Declarative metadata specification (`<: AbstractAlgSpec`) for linear solvers
(`AbstractLinearAlgorithm`). Keyword-only construction is enforced.

- `dense::Bool`: supports dense `AbstractMatrix` inputs.
- `sparse::Bool`: exploits sparse matrices.
- `iterative::Bool`: Krylov / matrix-free iterative method.
- `spd_only::Bool`: requires symmetric positive definite matrices.
- `rectangular::Bool`: supports rectangular (non-square) least-squares systems.
- `gpu::Bool`: supports GPU execution (native GPU arrays or GPU offload).
- `distributed::Bool`: supports MPI / distributed linear systems.
"""
struct LinearAlgSpec <: AbstractAlgSpec
    id::Symbol
    name::String
    provider::Union{Nothing, Symbol}
    families::Tuple{Vararg{Symbol}}
    domains::Tuple{Vararg{Symbol}}
    coverage::Symbol
    roles::Tuple{Vararg{Symbol}}
    tags::Tuple{Vararg{Symbol}}
    dense::Bool
    sparse::Bool
    iterative::Bool
    spd_only::Bool
    rectangular::Bool
    gpu::Bool
    distributed::Bool
    kwargs::NamedTuple
    constructor::Any
    applicable::Any
    extra::NamedTuple

    function LinearAlgSpec(
            ::_AlgSpecInternal, id::Symbol, name::String,
            provider::Union{Nothing, Symbol}, families::Tuple{Vararg{Symbol}},
            domains::Tuple{Vararg{Symbol}}, coverage::Symbol,
            roles::Tuple{Vararg{Symbol}}, tags::Tuple{Vararg{Symbol}},
            dense::Bool, sparse::Bool, iterative::Bool, spd_only::Bool,
            rectangular::Bool, gpu::Bool, distributed::Bool,
            kwargs::NamedTuple, constructor, applicable, extra::NamedTuple,
        )
        return new(
            id, name, provider, families, domains, coverage, roles, tags,
            dense, sparse, iterative, spd_only, rectangular, gpu, distributed,
            kwargs, constructor, applicable, extra,
        )
    end
end

const _LINEAR_ALG_SPEC_KEYS = fieldnames(LinearAlgSpec)

function _build_linear_alg_spec(;
        id::Symbol,
        name::AbstractString = String(id),
        provider::Union{Nothing, Symbol} = nothing,
        families = (),
        domains = (:linear,),
        coverage::Symbol = :recommended,
        roles = (),
        tags = (),
        dense::Bool = false,
        sparse::Bool = false,
        iterative::Bool = false,
        spd_only::Bool = false,
        rectangular::Bool = false,
        gpu::Bool = false,
        distributed::Bool = false,
        kwargs::NamedTuple = NamedTuple(),
        constructor = nothing,
        applicable = nothing,
        extra::NamedTuple = NamedTuple(),
    )
    return LinearAlgSpec(
        _AlgSpecInternal(),
        id, String(name), provider, _spec_symbols(families), _spec_symbols(domains),
        _check_spec_coverage(coverage), _spec_symbols(roles), _spec_symbols(tags),
        dense, sparse, iterative, spd_only, rectangular, gpu, distributed,
        kwargs, constructor, applicable, extra,
    )
end

function LinearAlgSpec(; kwargs...)
    resolved = _resolve_spec_kwargs(LinearAlgSpec, _LINEAR_ALG_SPEC_KEYS, kwargs)
    return _build_linear_alg_spec(; resolved...)
end

"""
    alg_spec(::Type{T}) -> Union{Nothing, AbstractAlgSpec, Tuple}
    alg_spec(alg) -> Union{Nothing, AbstractAlgSpec, Tuple}
    alg_spec(::Type{<:AbstractSciMLProblem}, ::Type{T}) -> Union{Nothing, AbstractAlgSpec, Tuple}
    alg_spec(prob::AbstractSciMLProblem, ::Type{T}) -> Union{Nothing, AbstractAlgSpec, Tuple}
    alg_spec(prob::AbstractSciMLProblem, alg) -> Union{Nothing, AbstractAlgSpec, Tuple}

Declarative metadata specification trait for solver algorithm types across SciML
domains (`AbstractODEAlgorithm`, `AbstractNonlinearAlgorithm`,
`AbstractOptimizationAlgorithm`, `AbstractLinearAlgorithm`, etc.). Downstream tooling can
use `alg_spec` for solver discovery, auto-selection, tagging, benchmarking, UI/docs
generation, and capability filtering without instantiating solvers.

Solver packages define a primary method dispatching on `::Type{<:MyAlg}` returning a
domain-specific `<: AbstractAlgSpec` struct (such as [`ODEAlgSpec`](@ref)) or a tuple of
specs when one solver exposes multiple standard configurations. When a solver behaves
differently for specific problem types (e.g., `NonlinearLeastSquaresProblem`, or an
`ODEProblem` whose function parameter is a `SplitFunction` such as
`ODEProblem{<:Any, <:Any, <:Any, <:Any, <:SplitFunction}`, since `SplitODEProblem(...)`
constructs an `ODEProblem`), packages may also specialize
`alg_spec(::Type{<:SpecificProblem}, ::Type{<:MyAlg})`; by default, the 2-argument
problem-aware forms delegate to the 1-argument `alg_spec(T)`. Wrapper packages may also
define methods for unwrapped foreign solver types.

The default for unregistered types is `nothing`.
"""
alg_spec(::Type) = nothing
alg_spec(::Type{<:AbstractSciMLProblem}, ::Type{T}) where {T} = alg_spec(T)
alg_spec(alg) = alg_spec(typeof(alg))
alg_spec(prob::AbstractSciMLProblem, ::Type{T}) where {T} = alg_spec(typeof(prob), T)
alg_spec(prob::AbstractSciMLProblem, alg) = alg_spec(typeof(prob), typeof(alg))
