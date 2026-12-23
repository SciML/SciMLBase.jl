module SciMLBase
if isdefined(Base, :Experimental) &&
        isdefined(Base.Experimental, Symbol("@max_methods"))
    @eval Base.Experimental.@max_methods 1
end
using ConstructionBase: ConstructionBase, getproperties
using RecipesBase: RecipesBase, @recipe, @series
using RecursiveArrayTools: RecursiveArrayTools, AbstractDiffEqArray,
    AbstractVectorOfArray, ArrayPartition, DiffEqArray,
    VectorOfArray, recursive_mean, vecarr_to_vectors,
    vecvecapply
using SciMLStructures: SciMLStructures
using SymbolicIndexingInterface: SymbolicIndexingInterface, ArraySymbolic,
    ContinuousTimeseries, NotSymbolic,
    NotTimeseries, ParameterIndexingProxy,
    ParameterTimeseriesCollection,
    ParameterTimeseriesIndex, ProblemState,
    ScalarSymbolic, SymbolCache, Timeseries,
    all_variable_symbols, current_time,
    default_values, get_all_timeseries_indexes,
    get_history_function, get_parameter_timeseries_collection, getname, getp, getsym,
    getu, hasname, independent_variable_symbols,
    is_markovian, is_observed, is_parameter,
    is_parameter_timeseries, is_time_dependent,
    is_timeseries_parameter, is_variable,
    parameter_index, parameter_symbols,
    parameter_values, remake_buffer,
    allvariables, solvedvariables,
    set_parameter!, set_state!, setsym,
    state_values, symbolic_container,
    symbolic_evaluate, symbolic_type,
    timeseries_parameter_index, variable_index,
    variable_symbols,
    with_updated_parameter_timeseries_values
using DocStringExtensions: DocStringExtensions, FIELDS, SIGNATURES, TYPEDEF,
    TYPEDFIELDS, TYPEDSIGNATURES
using LinearAlgebra: LinearAlgebra, I, UniformScaling, det, norm
using Statistics: Statistics, mean, median
using Distributed: Distributed, CachingPool, myid, nworkers, pmap, workers
using Markdown: Markdown
using Printf: Printf, @printf
import Preferences
using PreallocationTools: get_tmp, DiffCache, FixedSizeDiffCache
using FindFirstFunctions: Guesser, GuesserHint, KIND_BRACKET_GALLOP, searchsorted_first

import Logging, ArrayInterface, Random
using LoggingExtras: ActiveFilteredLogger
import IteratorInterfaceExtensions
import CommonSolve
import CommonSolve: solve, init, step!, solve!
import FunctionWrappersWrappers
import RuntimeGeneratedFunctions
import EnumX
import ADTypes: ADTypes, AbstractADType
import Accessors: @set, @reset, @delete, @insert
import StaticArraysCore: StaticArraysCore, SArray, SVector
import Adapt: adapt_structure, adapt

using SciMLOperators: SciMLOperators
using SciMLOperators:
    AbstractSciMLOperator, AbstractSciMLScalarOperator

import SciMLOperators:
    update_coefficients, update_coefficients!, islinear

# The SciMLOperators operator interface that SciMLBase reexports (see the matching
# `export` block further down), so that `using SciMLBase` on its own is enough to build
# the operator a `jac_prototype`, a `SplitFunction` or an `IncrementingODEFunction`
# takes, and to update and query it. Everything stays owned and documented upstream in
# SciMLOperators.
#
# This block is what sets the SciMLOperators compat floor: 1.19.0 is the first
# registered version that exports every name below (`BlockDiagonalOperator`,
# `TensorSumOperator` and `kronsum` arrived in 1.19.0, `has_concretization` in 1.13.0).
# Lowering the floor breaks precompilation, not just behavior.
using SciMLOperators: AddVector, AffineOperator, BlockDiagonalOperator,
    DiagonalOperator, FunctionOperator, IdentityOperator, InvertibleOperator,
    MatrixOperator, NullOperator, ScalarOperator, TensorProductOperator,
    TensorSumOperator, cache_operator, concretize, has_adjoint, has_concretization,
    has_exp, has_expmv, has_expmv!, has_ldiv, has_ldiv!, has_mul, has_mul!, isconstant,
    isconvertible, iscached, issquare, kronsum

using SciMLPublic: @public
using SciMLLogging: SciMLLogging, @SciMLMessage, @verbosity_specifier, AbstractVerbosityPreset,
    AbstractVerbositySpecifier, MessageLevel, ErrorLevel, WarnLevel, Silent, None, Minimal,
    Standard, Detailed, All

"""
    __solve(prob, alg, args...; kwargs...)

The low-level entry point that `CommonSolve.solve` forwards to after performing the
common pre-solve handling (such as argument checking and high-level error messages).
Solver packages add methods to `SciMLBase.__solve` dispatched on their problem and
algorithm types; this is the documented extension hook for implementing a solver.
Defining `__solve` rather than `solve` directly allows `SciMLBase.solve` to keep a
common implementation across all solvers.

Implementations should accept the same positional and keyword arguments that the
public `solve` method for the package accepts after `prob` and `alg`. They should
return the package's solution object and are responsible for honoring common
SciML keywords that apply to the problem family. Solver packages should dispatch
on concrete problem and algorithm types that they own, or on documented abstract
interfaces when that is the intended solver extension point, to avoid method
ambiguity with other packages.

See also [`__init`](@ref), which implements the reusable cache/iterator path.
"""
function __solve end

"""
    __init(prob, alg, args...; kwargs...)

The low-level entry point that `CommonSolve.init` forwards to after performing the
common pre-init handling (such as argument checking and high-level error messages).
Solver packages add methods to `SciMLBase.__init` dispatched on their problem and
algorithm types, returning the iterator/integrator object used by `solve!`; this is
the documented extension hook for implementing a solver. Defining `__init` rather than
`init` directly allows `SciMLBase.init` to keep a common implementation across all
solvers.

Implementations should construct and return the mutable cache, iterator, or
integrator object associated with the solver. That object should support
`solve!` and, when the corresponding algorithm trait returns `true`, direct
stepping through `step!`. Solver packages should keep `__init` keyword handling
consistent with `__solve` so that `solve(prob, alg; kwargs...)` and
`solve!(init(prob, alg; kwargs...))` agree when both paths are supported.

See also [`__solve`](@ref), which implements the direct solve path.
"""
function __init end

"""
    solution_new_retcode(sol, retcode)

Return a copy of the solution `sol` with its return code replaced by `retcode`. The
solution is otherwise left unchanged; this is used to update the `retcode` of an existing
solution (e.g. when an integrator finishes and the final status becomes known).

Solver packages extend this generic for the solution types they own. Methods should return
the same solution type with its return code replaced and preserve its other data.
"""
function solution_new_retcode end

# Local alias for the `Union{Function, Type}` callable bound (mirrors the
# unexported `Base.Callable`), so problem constructors can dispatch on it
# without a non-public qualified access to Base.
const Callable = Union{Function, Type}

"""
$(TYPEDEF)

Base abstract type for all SciML problem definitions. A concrete
`AbstractSciMLProblem` encodes the mathematical data that a solver consumes via
`solve`, `init`, or lower-level extension methods.

## Interface

Concrete problem types should document the mathematical problem they encode, the
accepted constructor forms, and the fields that solvers may use. Common fields
are:

  - `f`: the function, operator, or symbolic interface defining the equations.
  - `u0`: the initial state, initial guess, or state-like data when one exists.
  - `tspan`: the independent-variable interval for time-dependent problems.
  - `p`: parameters, defaulting to `NullParameters` when omitted.
  - `kwargs`: keyword arguments stored on the problem and forwarded to solves.
  - construction-layout metadata available through [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) when
    several constructors share one concrete representation.

Subtypes that expose state and parameters through symbolic indexing should
implement or delegate the `SymbolicIndexingInterface` methods. By default,
`prob[sym]` indexes state variables, `prob.ps[sym]` indexes parameters, and
`current_time(prob)` is `prob.tspan[1]` for time-dependent problems. Parameter
indexing through `prob[sym]` is reserved for state variables and errors so that
parameter access remains explicit through `prob.ps`.

Problem types with an in-place/out-of-place function distinction should encode
that choice in their type parameters and support [`isinplace`](@ref). Problem
types that allow solver aliasing should define a matching
[`AbstractAliasSpecifier`](@ref) subtype and document which stored arrays may be
aliased by solvers.
"""
abstract type AbstractSciMLProblem end

# Problems
"""
$(TYPEDEF)

Base type for differential equation problems. Concrete subtypes encode equations
whose state is advanced, constrained, or sampled over an independent-variable
domain.

## Interface

Differential equation problems generally provide `f`, `u0`, `tspan`, `p`, and
`kwargs` fields, and follow the [`AbstractSciMLProblem`](@ref) symbolic indexing
rules. The problem's function is usually a subtype of
[`AbstractDiffEqFunction`](@ref), or is converted to one by the concrete
constructor, and its in-place choice is returned by [`isinplace`](@ref).

Subtypes should document the mathematical form of their equation, the expected
call signatures of their functions, and any additional data such as mass
matrices, delays, noise processes, jumps, callbacks, or boundary conditions.
"""
abstract type AbstractDEProblem <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Marker supertype for auxiliary differential equation elements that are stored
inside higher-level problem definitions rather than solved directly.
"""
abstract type DEElement end

"""
$(TYPEDEF)

Marker supertype for sensitivity-problem metadata associated with differential
equation definitions.
"""
abstract type DESensitivity end

"""
$(TYPEDEF)

Base interface for linear system problems.

Concrete subtypes define systems such as `A * u = b`, optionally with an initial
guess for iterative solvers. The `bType` parameter records the right-hand side
type, and `isinplace` records whether the linear operator may mutate supplied
storage.

## Interface

Linear problems should provide `A`, `b`, `u0`, `p`, and `kwargs` fields. Matrix
and operator-backed definitions should use public matrix/operator interfaces
such as `AbstractMatrix` or `AbstractSciMLOperator`. Symbolic linear problems can
provide a symbolic container through an `f` or `symbolic_interface` field so that
state, parameter, and observed-value indexing delegates through
`SymbolicIndexingInterface`.
"""
abstract type AbstractLinearProblem{bType, isinplace} <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for eigenvalue problems.

Concrete subtypes define standard eigenvalue problems `A * v = lambda * v` or
generalized problems `A * v = lambda * B * v`.

## Interface

Eigenvalue problems should provide the operator `A`, an optional generalized
operator `B`, parameter storage `p`, optional initial guess `u0`, solver
selection metadata such as `num_eigenpairs`, `eigentarget`, and `shift`, plus
stored solver `kwargs`. Extra keyword arguments are forwarded to solvers.
"""
abstract type AbstractEigenvalueProblem <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for integral and quadrature problems.

The `isinplace` parameter records whether the integrand writes into supplied
storage. Concrete subtypes should document the integration domain, measure, batch
or sampled semantics, and whether the integrand has the call signature
`f(x, p)` or an in-place equivalent.

Integral problems commonly provide `f`, a domain or bounds field, `p`, and
stored solver `kwargs`, and use `NullParameters` when parameters are omitted.
"""
abstract type AbstractIntegralProblem{isinplace} <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for optimization problems.

The `isinplace` parameter records whether the objective or derivative callbacks
write into supplied storage. Concrete subtypes encode an objective function, an
initial optimizer, optional parameters, constraints, bounds, and solver keyword
arguments.

Optimization problems should provide symbolic indexing metadata through their
optimization function or cache when constructed from a symbolic system. Solvers
that support reusable caches should use [`AbstractOptimizationCache`](@ref).
"""
abstract type AbstractOptimizationProblem{isinplace} <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for reusable optimization solver caches.

Concrete caches must at least hold the optimization function, typically
`f <: OptimizationFunction`, and parameter values `p`. Caches that support
reinitialization may additionally provide a `reinit_cache` with replacement `u0`
and `p` values; `reinit!` and symbolic parameter access delegate through those
fields when present.
"""
abstract type AbstractOptimizationCache end

"""
$(TYPEDEF)

Base interface for nonlinear solve problems `f(u, p) = 0`.

The `uType` parameter records the initial guess type, and `isinplace` records
whether the nonlinear function writes residuals into supplied storage.

## Interface

Concrete subtypes should provide `f`, `u0`, `p`, and `kwargs` fields, plus any
solver-relevant bounds or problem metadata. State symbolic indexing reads and
writes `u0`; parameter indexing is exposed through `prob.ps`. Constructors should
wrap bare callables in an [`AbstractNonlinearFunction`](@ref) subtype when
needed.
"""
abstract type AbstractNonlinearProblem{uType, isinplace} <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for interval nonlinear problems. These problems search for a
zero of `f(t, p)` over an interval `tspan` rather than for a root near an
initial state `u0`.

Concrete subtypes should provide `f`, `tspan`, `p`, and `kwargs` fields. The
`isinplace` parameter records whether the function writes its value into supplied
storage, and the `uType` parameter is available for array-valued interval
residuals.
"""
abstract type AbstractIntervalNonlinearProblem{uType, isinplace} <:
AbstractNonlinearProblem{
    uType,
    isinplace,
} end
"""
$(TYPEDEF)

Base for types which define steady-state problems, i.e. finding the `u` for which
`du/dt = f(u, p, t) = 0`. This is a type alias for [`AbstractNonlinearProblem`](@ref),
since a steady state is the solution of the nonlinear system defined by the right-hand
side of the differential equation.

Steady-state problem types therefore follow the nonlinear problem interface: they
provide `f`, `u0`, `p`, and `kwargs`, encode the in-place convention in the
`isinplace` parameter, and expose state and parameter data through the same
symbolic indexing rules. They do not have a finite independent-variable value;
`SymbolicIndexingInterface.current_time(prob)` returns `Inf`.
"""
const AbstractSteadyStateProblem{
    uType, isinplace,
} = AbstractNonlinearProblem{
    uType,
    isinplace,
}

"""
$(TYPEDEF)

Base interface for problems that directly solve or sample an
[`AbstractNoiseProcess`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoiseProcess).
Concrete noise problems should provide a `noise` field, a `tspan`, and solver keyword arguments.
Their in-place behavior delegates to the stored noise process through [`isinplace`](@ref).
"""
abstract type AbstractNoiseProblem <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for ordinary differential equation problems.

Concrete ODE problems encode equations of the form `du/dt = f(u, p, t)`, or a
mass-matrix variant represented by the function object. The `uType`, `tType`,
and `isinplace` parameters record the initial state, promoted time span, and
function mutation convention.

## Interface

ODE problems should provide `f`, `u0`, `tspan`, `p`, and `kwargs`. A problem that
preserves an alternate construction layout should extend [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits).
The function should support either `f(u, p, t)` or
`f(du, u, p, t)` according to [`isinplace`](@ref). Stored keyword arguments such
as callbacks or tolerances are forwarded to solvers.
"""
abstract type AbstractODEProblem{uType, tType, isinplace} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for dynamical optimization problems represented through the ODE
problem hierarchy. Concrete subtypes follow the [`AbstractODEProblem`](@ref)
contract and add optimization-specific objective, control, or constraint metadata
in their concrete fields.
"""
abstract type AbstractDynamicOptProblem{uType, tType, isinplace} <:
AbstractODEProblem{uType, tType, isinplace} end

"""
$(TYPEDEF)

Base interface for discrete-time recurrence problems. Concrete subtypes follow
the [`AbstractODEProblem`](@ref) field conventions but interpret `tspan` as the
iteration or discrete independent-variable span and `f` as the state update map.
"""
abstract type AbstractDiscreteProblem{uType, tType, isinplace} <:
AbstractODEProblem{uType, tType, isinplace} end

"""
$(TYPEDEF)

Base interface for analytical problems. Analytical problems follow the
[`AbstractODEProblem`](@ref) contract while indicating that the solution is
defined directly from an analytical function rather than numerical time stepping.
"""
abstract type AbstractAnalyticalProblem{uType, tType, isinplace} <:
AbstractODEProblem{uType, tType, isinplace} end

"""
$(TYPEDEF)

Base interface for random ordinary differential equation problems.

RODE problems follow the differential equation problem conventions and add a
noise process that is available to the dynamics, typically through a function
signature involving `W(t)`. The `ND` parameter records the noise-rate prototype
or dimensionality metadata used to determine diagonal versus non-diagonal noise.
"""
abstract type AbstractRODEProblem{uType, tType, isinplace, ND} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for stochastic differential equation problems.

SDE problems provide a drift function, a noise function, an initial state,
parameters, a time span, and noise-process metadata. Concrete subtypes commonly
store the drift/noise pair as `f` and `g`, plus `noise`, `noise_rate_prototype`,
`seed`, and `kwargs`.

The `ND` parameter records the noise-rate prototype. When it is `Nothing`, the
problem is treated as diagonal noise by [`is_diagonal_noise`](@ref); otherwise
the prototype describes the shape of the noise-rate output.
"""
abstract type AbstractSDEProblem{uType, tType, isinplace, ND} <:
AbstractRODEProblem{uType, tType, isinplace, ND} end

"""
$(TYPEDEF)

Base interface for differential-algebraic equation problems.

Concrete DAE problems encode residual equations involving both `u` and `du`,
with initial guesses for each. The `uType`, `duType`, `tType`, and `isinplace`
parameters record the state, derivative state, time span, and residual mutation
convention.

DAE problem subtypes should document their residual signature, usually
`f(resid, du, u, p, t)` for in-place functions or `f(du, u, p, t)` for
out-of-place functions, and any initialization data used to make initial
conditions consistent.
"""
abstract type AbstractDAEProblem{uType, duType, tType, isinplace} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for delay differential equation problems.

Concrete DDE problems follow the differential equation problem conventions and
add history data plus lag metadata. The `lType` parameter records the lag
specification type, and the function should document how it queries the history
function, commonly through `h(p, t)` or a solver-provided history interface.
"""
abstract type AbstractDDEProblem{uType, tType, lType, isinplace} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for DDE problems whose delays are constant over the solve.
Concrete subtypes follow the [`AbstractDDEProblem`](@ref) contract and should
provide the constant lag collection used by discontinuity handling and method
selection.
"""
abstract type AbstractConstantLagDDEProblem{uType, tType, lType, isinplace} <:
AbstractDDEProblem{uType, tType, lType, isinplace} end

"""
$(TYPEDEF)

Base interface for second-order ODE problems. These problems are represented in
the ODE hierarchy for solver interoperability, but their constructors preserve
second-order structure through concrete fields or [`problem_type`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#Problem-Traits) metadata.
"""
abstract type AbstractSecondOrderODEProblem{uType, tType, isinplace} <:
AbstractODEProblem{uType, tType, isinplace} end

"""
$(TYPEDEF)

Base interface for boundary value problems.

Concrete BVP problems follow the ODE problem conventions and add boundary
condition functions and boundary data. The `nlls` parameter records whether the
boundary conditions are interpreted in a nonlinear least-squares form.

Subtypes should document their differential equation function, boundary condition
signature, initial mesh or guess, parameter storage, and how boundary residuals
are laid out.
"""
abstract type AbstractBVProblem{uType, tType, isinplace, nlls} <:
AbstractODEProblem{uType, tType, isinplace} end

"""
$(TYPEDEF)

Base interface for jump process problems.

Jump problems wrap an inner SciML problem and a jump collection. Symbolic
indexing, parameter access, state access, and current time delegate to the inner
problem. Concrete subtypes should provide the wrapped problem, jump definitions,
aggregation metadata, RNG/seed handling, and solver keyword arguments.
"""
abstract type AbstractJumpProblem{P, J} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for stochastic delay differential equation problems.

SDDE problems combine the SDE and DDE contracts: they provide drift and noise
functions, history data, lag metadata, noise-process metadata, parameters, and a
time span. The `ND` parameter records noise-rate prototype metadata and the
`lType` parameter records delay metadata.
"""
abstract type AbstractSDDEProblem{uType, tType, lType, isinplace, ND} <: AbstractDEProblem end

"""
$(TYPEDEF)

Base interface for SDDE problems whose delays are constant over the solve.
Concrete subtypes follow the [`AbstractSDDEProblem`](@ref) contract and should
provide the constant lag collection used by discontinuity handling and method
selection.
"""
abstract type AbstractConstantLagSDDEProblem{uType, tType, lType, isinplace, ND} <:
AbstractSDDEProblem{uType, tType, lType, isinplace, ND} end

"""
$(TYPEDEF)

Base interface for partial differential equation problems.

SciMLBase only defines the high-level PDE problem interface. Concrete PDE
problem types or discretization packages should document the symbolic or
discrete PDE representation, independent/dependent variables, domains,
parameters, boundary/initial conditions, and the discretization metadata needed
to transform the PDE into solver-ready SciML problems.
"""
abstract type AbstractPDEProblem <: AbstractDEProblem end

# Algorithms
"""
$(TYPEDEF)

Base interface for solver algorithm objects. A concrete `AbstractSciMLAlgorithm`
selects the numerical method used by `solve`, `init`, or lower-level extension
methods for an `AbstractSciMLProblem`.

## Interface

Concrete algorithms should be lightweight configuration objects. Solver-specific
options belong in the algorithm constructor, while options shared by a whole
problem family stay as `solve` or `init` keyword arguments. Solver packages
normally implement dispatches such as:

```julia
CommonSolve.solve(
    prob::AbstractSciMLProblem, alg::AbstractSciMLAlgorithm;
    kwargs...
)
```

Algorithms should implement the relevant trait methods in `alg_traits.jl` when
their behavior differs from the default, such as adaptivity, supported number
types, automatic-differentiation behavior, solver order, stochastic integral
interpretation, or support for the caching and stepping interfaces. `remake` can
be used internally by solver packages to replace algorithm components such as
automatic-differentiation chunk sizes, but it is not part of the public user API
for choosing methods.
"""
abstract type AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for differential equation solver algorithms. Concrete subtypes
dispatch on differential equation problem types and should document the equation
families, state types, callbacks, events, interpolation, and initialization
features they support.

Differential equation algorithms participate in common traits such as
`isadaptive`, `isdiscrete`, `allowscomplex`, `alg_order`,
`isautodifferentiable`, `forwarddiffs_model`, and
`allows_late_binding_tstops`. The default trait values are conservative, so
solver packages should override them for concrete algorithms where appropriate.
"""
abstract type AbstractDEAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for linear solve algorithms. Concrete subtypes select methods for
`AbstractLinearProblem` instances, including direct factorizations, iterative
methods, preconditioner choices, and matrix-free operator handling.

Algorithm-specific choices such as factorization strategy, Krylov options, or
preconditioner configuration should be constructor fields on the concrete
algorithm. Shared solve controls remain keyword arguments to the solve call.
"""
abstract type AbstractLinearAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for nonlinear solve algorithms. Concrete subtypes select methods
for `AbstractNonlinearProblem` instances and should document their support for
in-place residuals, Jacobian information, bounds, line searches, trust regions,
termination controls, and reusable caches.
"""
abstract type AbstractNonlinearAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for interval nonlinear solve algorithms. Concrete subtypes solve
`AbstractIntervalNonlinearProblem` instances by searching for zeros over a
provided interval, commonly using bracketing or interval-based methods.

Concrete algorithms should document whether they require a sign change, how they
handle array-valued residuals, and which termination tolerances or bracketing
assumptions they use.
"""
abstract type AbstractIntervalNonlinearAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for integral and quadrature algorithms. Concrete subtypes solve
`AbstractIntegralProblem` instances and should document their domain support,
adaptive or fixed-sample behavior, batching semantics, random number usage, and
whether in-place integrands are supported.
"""
abstract type AbstractIntegralAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for optimization algorithms. Concrete subtypes solve
`AbstractOptimizationProblem` instances and should document their support for
bounds, nonlinear constraints, callbacks, gradients, Hessians, constraint
Jacobians, and reusable caches.

Optimization solver packages should override the optimization capability traits
in `alg_traits.jl`, such as `allowsbounds`, `requiresgradient`, `allowsfg`,
`allowsfgh`, `allowsconstraints`, and `allowscallback`, when the defaults do not
describe a concrete algorithm.
"""
abstract type AbstractOptimizationAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for steady-state algorithms. Concrete subtypes solve
`AbstractSteadyStateProblem` instances, usually by reusing ODE time-stepping,
nonlinear solve, or specialized fixed-point machinery to find `du/dt = 0`.

Concrete algorithms should document whether they expect an ODE-style inner
algorithm, a nonlinear solver, or a direct steady-state method, and how common
termination tolerances are interpreted.
"""
abstract type AbstractSteadyStateAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for boundary value problem algorithms. Concrete subtypes solve
`AbstractBVProblem` instances and should document their collocation, shooting,
mesh-adaptation, nonlinear-solver, and boundary-residual layout assumptions.
"""
abstract type AbstractBVPAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for ordinary differential equation algorithms. Concrete subtypes
solve `AbstractODEProblem` instances and should document their order, adaptivity,
stiffness assumptions, dense-output support, callback/event support, and
compatibility with mass matrices or split problem formulations.
"""
abstract type AbstractODEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for algorithms that preserve second-order ODE structure. Concrete
subtypes should document whether they operate on a native second-order
formulation or on a first-order transformed problem, and which callback,
interpolation, and mass-matrix features remain available.
"""
abstract type AbstractSecondOrderODEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for random ordinary differential equation algorithms. Concrete
subtypes solve `AbstractRODEProblem` instances and should document the noise
process assumptions, interpolation behavior, and how random forcing is sampled
or queried during a step.
"""
abstract type AbstractRODEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for stochastic differential equation algorithms. Concrete
subtypes solve `AbstractSDEProblem` instances and should document their
stochastic integral interpretation, supported noise structures, adaptive behavior
and any restrictions such as additive-noise or Wiener-only assumptions.

SDE algorithms should override `alg_interpretation`, and may need to override
`allows_non_wiener_noise` or `requires_additive_noise`.
"""
abstract type AbstractSDEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for differential-algebraic equation algorithms. Concrete subtypes
solve `AbstractDAEProblem` instances and should document their DAE index
assumptions, mass-matrix or residual form, consistent-initial-condition handling,
and supported `DAEInitializationAlgorithm` choices.
"""
abstract type AbstractDAEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for delay differential equation algorithms. Concrete subtypes
solve `AbstractDDEProblem` instances and should document their lag support,
history interpolation, discontinuity handling, and callback/event behavior.
"""
abstract type AbstractDDEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for stochastic delay differential equation algorithms. Concrete
subtypes combine the delay and stochastic algorithm contracts, including support
for lag metadata, history interpolation, noise structures, stochastic integral
interpretation, and discontinuity handling.
"""
abstract type AbstractSDDEAlgorithm <: AbstractDEAlgorithm end

"""
$(TYPEDEF)

Base interface for ensemble execution algorithms. These algorithms choose how
many related problem solves are scheduled for an `AbstractEnsembleProblem`; they
do not choose the numerical method for an individual trajectory.

Concrete subtypes should document the execution backend, serialization
requirements, random number behavior, task or process scheduling, and any
limitations on callbacks, reductions, or output functions.
"""
abstract type EnsembleAlgorithm <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for sensitivity algorithms passed through the `sensealg` keyword
argument to `solve`. A `sensealg` value chooses the method used to differentiate
the solver call, such as forward sensitivity equations, adjoint sensitivity
equations, direct AD through solver operations, second-order methods, or
shadowing methods for long-time averages.

`SciMLBase` owns the lightweight dispatch interface and fallback errors, while
sensitivity packages provide the concrete algorithms and ChainRules definitions
that implement derivatives of `solve`. Concrete sensitivity algorithms should be
small configuration objects: they should describe how derivatives are computed,
not store the problem being differentiated.

The type parameters are part of the dispatch key for downstream sensitivity
packages. Concrete algorithms should document the meaning of those parameters,
the supported problem families, the differentiable quantities (`u0`, `p`, save
values, observables, or problem-specific data), the automatic-differentiation
backends they use, and any restrictions on callbacks, events, mutation,
interpolation, or saved output.
"""
abstract type AbstractSensitivityAlgorithm{CS, AD, FDT} <: AbstractSciMLAlgorithm end

"""
$(TYPEDEF)

Base interface for sensitivity algorithms that differentiate through, or
otherwise overload, solver behavior. Subtypes participate in the `solve`
automatic-differentiation path by providing rules that replace the default
fallbacks for forward-mode and/or reverse-mode differentiation.

Concrete subtypes should document whether they differentiate the numerical solver
directly, solve auxiliary sensitivity equations, or combine solver rules with an
AD backend. They should also specify which solver features remain differentiable,
how saved values and interpolation are treated, and what happens for unsupported
problem or callback features.
"""
abstract type AbstractOverloadingSensitivityAlgorithm{CS, AD, FDT} <:
AbstractSensitivityAlgorithm{CS, AD, FDT} end

"""
$(TYPEDEF)

Base interface for forward sensitivity algorithms. Forward sensitivity methods
propagate tangent information alongside the primal solve and are typically used
when the derivative seed dimension is modest or when the caller needs full
solution sensitivities.

Concrete subtypes should document how tangent information is initialized,
propagated, and returned; which inputs are differentiated; how parameters and
initial conditions are seeded; and which problem, parameter, event, and callback
features are supported. If the method relies on an AD backend for Jacobian-vector
products or local derivative calculations, that backend and its limitations
should be documented by the concrete algorithm.
"""
abstract type AbstractForwardSensitivityAlgorithm{CS, AD, FDT} <:
AbstractOverloadingSensitivityAlgorithm{CS, AD, FDT} end

"""
$(TYPEDEF)

Base interface for adjoint sensitivity algorithms. Adjoint methods implement the
reverse-mode differentiation path for `solve`, propagating cotangents from saved
solution values or user objectives back to differentiable problem data.

Concrete subtypes should document their adjoint equation, what primal-solve data
must be retained or recomputed, checkpointing behavior, interpolation
requirements, vector-Jacobian product backend, and assumptions about callbacks,
events, discontinuities, noise, and mutation. They should also state which
solution outputs and problem fields may receive gradients.
"""
abstract type AbstractAdjointSensitivityAlgorithm{CS, AD, FDT} <:
AbstractOverloadingSensitivityAlgorithm{CS, AD, FDT} end

"""
$(TYPEDEF)

Base interface for second-order sensitivity algorithms. These algorithms compute
Hessian, Hessian-vector, or related second-derivative information for solver
outputs or objectives.

Concrete subtypes should document the first-order sensitivity method or AD
backend they build on, the supported second-derivative product or materialized
array form, how seeds and cotangents are represented, and any restrictions on
problem types, callbacks, saved output, or nested AD backends.
"""
abstract type AbstractSecondOrderSensitivityAlgorithm{CS, AD, FDT} <:
AbstractOverloadingSensitivityAlgorithm{CS, AD, FDT} end

"""
$(TYPEDEF)

Base interface for shadowing sensitivity algorithms. Shadowing methods estimate
derivatives of long-time statistics or trajectory-dependent quantities in
dynamical systems where direct trajectory sensitivities may be unsuitable.

Concrete subtypes should document the dynamical-systems assumptions required by
the method, how trajectories and transients are selected, what objective or
statistic is differentiated, how tangent or adjoint shadowing directions are
computed, and which solver features, callbacks, and parameterizations are
supported.
"""
abstract type AbstractShadowingSensitivityAlgorithm{CS, AD, FDT} <:
AbstractOverloadingSensitivityAlgorithm{CS, AD, FDT} end

"""
$(TYPEDEF)

Base interface for DAE initialization algorithms selected by the `initializealg`
keyword. Concrete subtypes control how solvers check, skip, or repair initial
conditions before integration starts.

Solver packages implement initialization by passing these algorithms to
[`get_initial_values`](@ref). That hook returns `(u0, p, success)`, where `u0`
and `p` are the state and parameter objects that should be used for the
initialized problem. Concrete algorithms should document which problem metadata
they require, whether they leave current values unchanged or solve an auxiliary
problem, and which tolerances or inner nonlinear solvers they use.
"""
abstract type DAEInitializationAlgorithm <: AbstractSciMLAlgorithm end

"""
    struct NoInit <: DAEInitializationAlgorithm

An initialization algorithm that skips consistency checks and auxiliary
initialization solves.

`get_initial_values(prob, value_provider, f, NoInit(), isinplace)` returns
`(state_values(value_provider), parameter_values(value_provider), true)`.
It does not inspect residuals, does not mutate `u0`, `du0`, or `p`, and does
not require tolerances or nonlinear solver algorithms.

!!! warning
    Using `NoInit()` with inconsistent initial conditions will likely cause
    solver failures or incorrect results. Use it only when the caller has
    already established that the supplied values satisfy the problem's
    initialization constraints.
"""
struct NoInit <: DAEInitializationAlgorithm end

"""
    struct CheckInit <: DAEInitializationAlgorithm

An initialization algorithm that verifies the current values without attempting
to repair them.

`get_initial_values` methods for `CheckInit` require the keyword `abstol`. For
mass-matrix differential problems, only algebraic equations are checked. For
DAE problems, the full DAE residual is checked. Residual norms use
`integrator.opts.internalnorm` when available and `LinearAlgebra.norm`
otherwise.

If the residual norm is at most `abstol`, the current
`state_values(integrator)` and `parameter_values(integrator)` are returned with
`success == true`. If the residual norm is larger than `abstol`, a
`CheckInitFailureError` is thrown. `CheckInit` never changes the current state,
derivative state, or parameters.
"""
struct CheckInit <: DAEInitializationAlgorithm end

"""
    struct OverrideInit <: DAEInitializationAlgorithm

An initialization algorithm that uses initialization metadata stored on a
SciMLFunction to compute replacement state and parameter values.

When `f` has non-`nothing` [`OverrideInitData`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Init_Solve/), `get_initial_values`
updates the stored initialization problem from the current value provider,
solves it when it is nontrivial, and maps the initialization result back to the
original problem's `u0` and `p`. If `f` has no initialization data,
`OverrideInit` is a successful no-op and returns the current state and
parameters.

Nontrivial initialization problems require `abstol` and `reltol`; values stored
in the `OverrideInit` object take priority over keywords passed to
`get_initial_values`. A nonlinear solver algorithm can be supplied either as
`OverrideInit(; nlsolve = alg)` or as the `nlsolve_alg` keyword to
`get_initial_values`, with the call keyword taking priority. Additional keywords
are forwarded to the inner `solve`.

Trivial initialization problems are not solved and therefore do not require
`nlsolve_alg`, `abstol`, or `reltol`; their mapping hooks are applied directly.
For nonlinear least-squares initialization, `success` requires both a successful
solver return code and a final residual norm no larger than `abstol`.

## Fields

- `abstol`: Default absolute tolerance for the initialization solver.
- `reltol`: Default relative tolerance for the initialization solver.
- `nlsolve`: Default nonlinear solver algorithm for initialization.
"""
struct OverrideInit{T1, T2, F} <: DAEInitializationAlgorithm
    abstol::T1
    reltol::T2
    nlsolve::F
end

function OverrideInit(; abstol = nothing, reltol = nothing, nlsolve = nothing)
    return OverrideInit(abstol, reltol, nlsolve)
end
OverrideInit(abstol) = OverrideInit(; abstol, nlsolve = nothing)

# PDE Discretizations

"""
$(TYPEDEF)

Optional common base for discretization algorithms. Packages participate in the
discretization interface by extending [`discretize`](@ref) and optionally
[`symbolic_discretize`](@ref) for the high-level representation and algorithm
types they support. A package may instead subtype a more specific public
algorithm hierarchy that it owns; subtyping `AbstractDiscretization` is not
required to extend those functions.

Concrete discretizations should document the input problem or system types they
accept, the numerical discretization they apply, the generated problem type, and
the metadata needed to map the numerical solution back to the original variables
and domains.
"""
abstract type AbstractDiscretization <: AbstractSciMLAlgorithm end

# Discretization metadata
"""
$(TYPEDEF)

Base interface for metadata produced by a discretization. The `hasTime` type
parameter records whether the wrapped solution has an independent time axis.
Use `Val(true)` for time-dependent PDE solution wrappers and `Val(false)` for
time-independent wrappers; this value parameter is what
[`wrap_sol`](@ref SciMLBase.wrap_sol) uses to choose between
[`PDETimeSeriesSolution`](@ref SciMLBase.PDETimeSeriesSolution) and
[`PDENoTimeSolution`](@ref SciMLBase.PDENoTimeSolution).

Concrete metadata types should store enough information for PDE solution wrappers
to recover the original variables, domains, dependent-variable layout, and the
solver-ready problem or solution generated by the discretizer.
"""
abstract type AbstractDiscretizationMetadata{hasTime} end

"""
$(TYPEDEF)

Metadata of a discretizer whose wrapped solutions differentiate in reverse mode:
`sol[sym]`, `sol[sym, inds...]` and `sol(args...; dv)` get rules in the ChainRulesCore,
Mooncake and Enzyme extensions that route the cotangent to `sol.original_sol`, whose rules
the solver packages provide, through
[`pde_index_cotangent`](@ref SciMLBase.pde_index_cotangent) and
[`pde_call_cotangent`](@ref SciMLBase.pde_call_cotangent), which the discretizer
implements for its metadata type. The solutions of metadata that subtypes
[`AbstractDiscretizationMetadata`](@ref SciMLBase.AbstractDiscretizationMetadata) directly
get none of these rules.
"""
abstract type AbstractDifferentiableDiscretizationMetadata{hasTime} <:
AbstractDiscretizationMetadata{hasTime} end

# Monte Carlo Simulations
"""
$(TYPEDEF)

Base interface for ensemble problems.

An `AbstractEnsembleProblem` describes many related solves generated from a
template problem. Concrete subtypes should expose the template problem, a
trajectory-generation hook, an output hook, a batch reduction hook, and any
initial reduction state needed by ensemble solvers. The standard concrete
implementation is [`EnsembleProblem`](@ref).
"""
abstract type AbstractEnsembleProblem <: AbstractSciMLProblem end

"""
$(TYPEDEF)

Base interface for algorithms that estimate ensemble quantities during an
ensemble solve.

Concrete estimator algorithms can be used by ensemble workflows to decide when a
Monte Carlo estimate has converged, how many trajectories are required, or how
batch reductions should be interpreted. Subtypes should document the statistic
they estimate, the stopping criterion, and the reduction state they require.
"""
abstract type AbstractEnsembleEstimator <: AbstractSciMLAlgorithm end

export EnsembleProblem
export EnsembleSolution, EnsembleTestSolution, EnsembleSummary

"""
$(TYPEDEF)

Base interface for interpolation objects carried by SciML solutions. Concrete
interpolation types describe how saved values are reconstructed between stored
solution points.

Concrete subtypes should document the interpolation order, whether derivatives
are available, the cache data they need from the solution, and which
`interpolation` or `interpolation!` methods they implement. Interpolation
objects are usually solver-owned implementation details, but solution types use
this supertype to expose consistent stripping and summary behavior.
"""
abstract type AbstractDiffEqInterpolation end

"""
$(TYPEDEF)

Developer interface for differential-equation solver option containers.

SciMLBase currently stores most common solve options as keyword arguments rather
than through concrete `AbstractDEOptions` subtypes. The abstract type remains as
a compatibility hook for solver packages that need to share option-container
types without introducing a dependency cycle.

# Extension Rules

Solver packages may subtype `AbstractDEOptions` for a concrete options container.
The subtype owns its fields and constructors; SciMLBase does not require a field
layout. User-facing options must still be accepted through the documented `solve`
and `init` keywords, and a solver must not require applications to inspect the
container directly.

# Example

```julia
struct MySolverOptions{T} <: SciMLBase.AbstractDEOptions
    abstol::T
end
```
"""
abstract type AbstractDEOptions end

"""
$(TYPEDEF)

Base interface for solver caches used by differential equation integrators.
Concrete caches hold reusable arrays, factorizations, random increments,
temporary workspaces, or other mutable state needed across steps.

Solver packages should keep cache fields internal to the concrete integrator and
expose only the public cache accessors that are safe for users or callbacks,
such as `get_tmp_cache`, `user_cache`, `full_cache`, and the state-specific cache
helpers.
"""
abstract type DECache end

"""
$(TYPEDEF)

Common supertype for callback objects accepted by differential-equation solvers.

Concrete callbacks describe user or solver actions that run during integration,
such as event handling, state modification, saving, or termination. Callback
sets are represented by `CallbackSet`, while event callbacks generally subtype
`AbstractContinuousCallback` or `AbstractDiscreteCallback`.
"""
abstract type DECallback end

"""
$(TYPEDEF)

Base interface for callbacks that locate events inside a solver step.

Continuous callbacks define a condition whose zero crossing is detected by the
solver, optionally using interpolation and root finding, before applying an
effect to the integrator. Concrete subtypes must document their condition and
effect signatures and any assumptions about interpolation or event direction.
"""
abstract type AbstractContinuousCallback <: DECallback end

"""
$(TYPEDEF)

Base interface for callbacks evaluated at solver-controlled points without
continuous root finding.

Discrete callbacks usually test a condition at accepted steps, initialization,
or other solver-defined synchronization points, then apply an effect to the
integrator. Concrete subtypes must document when their condition is evaluated
and which integrator mutations their effects may perform.
"""
abstract type AbstractDiscreteCallback <: DECallback end

# Integrators
"""
$(TYPEDEF)

Base interface for differential equation integrators returned by `init`.
Integrators are mutable iterator-like solver states that can be advanced by
`step!`, finished by `solve!`, inspected or modified by callbacks, and
reinitialized when the concrete solver supports it.

The type parameters record the algorithm type `Alg`, the in-place/out-of-place
function convention `IIP`, the state type `U`, and the independent-variable type
`T`. Concrete integrators commonly expose fields such as `u`, `t`, `p`, `f`,
`alg`, `opts`, and `sol`, and should implement the relevant methods from the
integrator interface: stepping, cache access, state/time mutation, saving,
symbolic indexing, error checking, and optional RNG/reinitialization support.
"""
abstract type DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for steady-state integrators. These are returned by steady-state
`init` methods when the solver supports an iterator or cache interface for
finding an equilibrium.

Concrete subtypes follow the `DEIntegrator` conventions, but their independent
variable type is `Nothing` because the solve target is a terminal steady state
rather than a time series.
"""
abstract type AbstractSteadyStateIntegrator{Alg, IIP, U} <:
DEIntegrator{Alg, IIP, U, Nothing} end

"""
$(TYPEDEF)

Base interface for ODE integrators. Concrete subtypes advance an
`AbstractODEProblem` with an `AbstractODEAlgorithm` and should implement the
standard differential equation integrator operations for stepping, interpolation,
callback handling, saving, and cache access.
"""
abstract type AbstractODEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for second-order ODE integrators. Concrete subtypes preserve, or
wrap, second-order problem structure while following the standard `DEIntegrator`
stepping, callback, saving, and cache contracts.
"""
abstract type AbstractSecondOrderODEIntegrator{Alg, IIP, U, T} <:
DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for RODE integrators. Concrete subtypes advance random ordinary
differential equation problems and should document how they expose or update the
noise process during stepping and interpolation.
"""
abstract type AbstractRODEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for SDE integrators. Concrete subtypes advance stochastic
differential equation problems and should implement the standard integrator
operations plus any RNG, noise-cache, stochastic-interpolation, and
noise-process access required by the solver.
"""
abstract type AbstractSDEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for DDE integrators. Concrete subtypes advance delay differential
equation problems and should document their history interpolation, lag handling,
discontinuity tracking, callback behavior, and cache access.
"""
abstract type AbstractDDEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for DAE integrators. Concrete subtypes advance differential-
algebraic equation problems and should document their residual form, derivative
state handling, initialization behavior, algebraic consistency checks, and
callback reinitialization support.
"""
abstract type AbstractDAEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

"""
$(TYPEDEF)

Base interface for SDDE integrators. Concrete subtypes combine the stochastic
and delay integrator contracts, including RNG/noise handling, history
interpolation, lag metadata, discontinuity tracking, and callback behavior.
"""
abstract type AbstractSDDEIntegrator{Alg, IIP, U, T} <: DEIntegrator{Alg, IIP, U, T} end

# Solutions
"""
$(TYPEDEF)

Abstract supertype for solutions whose result has no saved independent-variable
axis. Concrete subtypes represent terminal outputs such as linear solves,
nonlinear solves, integrals, optimization solves, and other problems where the
primary result is the object stored in `sol.u`.

## Interface

Concrete subtypes must provide a `u` field. The array interface forwards to this
field: `size(sol) == size(sol.u)`, `sol[i] == sol.u[i]`, multidimensional
integer indexing is forwarded to `sol.u`, `sol[:]` returns `sol.u[:]`, and
`A * sol` forwards to `A * sol.u` for matrix-like `A`.

Subtypes that support mutation through the solution object should make
`sol[i] = value` update `sol.u[i]`. Symbolic state indexing is available when the
associated problem or cache implements the `SymbolicIndexingInterface` metadata;
parameter indexing should use `sol.ps`.

Common optional fields are `retcode`, `prob`, `alg`, `resid`, `original`, and
`stats`. Solver-specific solution types should document which of these fields
they provide.
"""
abstract type AbstractNoTimeSolution{T, N} <: AbstractArray{T, N} end

"""
$(TYPEDEF)

Abstract supertype for solutions that save a time series or another
ordered independent-variable series. Concrete subtypes are array-like views of
the saved states and store the raw saved values in `sol.u` with matching
independent-variable values in `sol.t`.

## Interface

Concrete subtypes must provide `u` and `t` fields with matching saved-value
indices. `sol[j]` is the saved state at `sol.t[j]`. Component indexing places
state indices before the saved-value index, so `sol[i, j]` is the `i`th
component of `sol.u[j]`, `sol[i, :]` is the time series of the `i`th component,
and higher-dimensional states follow the same rule, e.g. `sol[i, k, j]`.

The array dimensions describe the component axes plus the saved-value axis. For
multi-component states this means `length(sol)` can differ from `length(sol.t)`;
use `length(sol.t)` or `eachindex(sol.t)` when iterating over saved times.

Time-series solutions should provide `prob`, `alg`, `interp`, `dense`,
`retcode`, and `stats` fields when those concepts apply. Dense or piecewise
interpolation is exposed through callable syntax such as `sol(t)` and
`sol(t; idxs)` when the stored interpolation supports it. Symbolic state,
observed-variable, and parameter access is delegated through the
`SymbolicIndexingInterface` metadata on the solution's problem, with
time-varying parameter support supplied through `sol.discretes` and
`sol.saved_subsystem` when present.
"""
abstract type AbstractTimeseriesSolution{T, N, A} <: AbstractDiffEqArray{T, N, A} end

"""
$(TYPEDEF)

Abstract supertype for solutions from ensemble solves. An ensemble solution
stores a collection of trajectory results or summary trajectories in `sol.u` and
uses the `RecursiveArrayTools.AbstractVectorOfArray` interface so trajectories
can be indexed and plotted as a single array-like object.

## Interface

Concrete subtypes must provide a `u` field containing the trajectory solutions or
trajectory-like arrays. Standard ensemble solutions also provide `elapsedTime`,
`converged`, and optionally `stats`. Calling an ensemble solution forwards the
call to each trajectory in `sol.u`, so `sol(args...; kwargs...)` returns the
collection `[trajectory(args...; kwargs...) for trajectory in sol.u]` when the
stored trajectories are callable.

Analysis and plotting utilities assume that each element of `sol.u` is either an
`AbstractSciMLSolution` or follows the corresponding array/callable solution
interface closely enough for the requested operation.
"""
abstract type AbstractEnsembleSolution{T, N, A} <: AbstractVectorOfArray{T, N, A} end

"""
$(TYPEDEF)

Abstract supertype for saved stochastic noise processes. Noise processes are
`AbstractDiffEqArray`s so that saved noise values can be indexed consistently
with differential equation solutions while also carrying enough state for
stochastic solvers to replay, interpolate, or extend the noise path.

## Interface

Concrete subtypes are expected to expose the saved noise values through the
`AbstractDiffEqArray` interface and to be callable at an independent-variable
value when the process supports interpolation. The `isinplace` parameter records
whether the process updates supplied storage in-place. Solver code may also rely
on noise-process fields such as the current time and current noise value, so
concrete noise process types should document their own state fields and
mutation/reset semantics.
"""
abstract type AbstractNoiseProcess{T, N, A, isinplace} <: AbstractDiffEqArray{T, N, A} end

"""
    AbstractSciMLSolution

Union of all base SciML solution interfaces:
[`AbstractTimeseriesSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractTimeseriesSolution), [`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution),
[`AbstractEnsembleSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractEnsembleSolution), and [`AbstractNoiseProcess`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoiseProcess).

This is a union rather than an abstract supertype so each solution family can
subtype the appropriate array interface directly. Use it for dispatch that
accepts any SciML solution, and use the narrower abstract solution types when a
method requires a time-series, no-time, ensemble, or noise-process contract.
"""
const AbstractSciMLSolution = Union{
    AbstractTimeseriesSolution,
    AbstractNoTimeSolution,
    AbstractEnsembleSolution,
    AbstractNoiseProcess,
}

"""
$(TYPEDEF)

Abstract interface for no-time solutions of linear systems. Concrete subtypes
store the computed solution in `u` and should follow the
[`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) array-forwarding contract. Linear solve
solutions commonly include `resid`, `alg`, `retcode`, `iters`, `cache`, and
`stats` fields so callers can inspect convergence and reuse solver caches.
"""
abstract type AbstractLinearSolution{T, N} <: AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Abstract interface for no-time eigenvalue problem solutions. Concrete subtypes
store the computed eigenvalues in `u`, follow the
[`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) contract, and should document where eigenvectors,
residuals, the original problem, algorithm, return code, and solver statistics
are stored.
"""
abstract type AbstractEigenvalueSolution{T, N} <: AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Abstract interface for no-time nonlinear equation solutions. Concrete subtypes
store the root or fixed point in `u` and the residual in a solver-specific
`resid` field when available. These solutions follow the
[`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) contract and commonly provide `prob`, `alg`,
`retcode`, `original`, bracket endpoints for interval methods, and `stats`.
"""
abstract type AbstractNonlinearSolution{T, N} <: AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Abstract interface for no-time integral or quadrature solutions. Concrete
subtypes store the estimated integral in `u`, follow the
[`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) contract, and commonly provide `resid`, `prob`,
`alg`, `retcode`, `chi`, and `stats` fields for solver diagnostics.
"""
abstract type AbstractIntegralSolution{T, N} <: AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Abstract interface for no-time optimization solutions. Concrete subtypes store
the optimizer or minimizer in `u` and follow the
[`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) contract. Optimization solutions commonly expose
`alg`, `objective`, `retcode`, `original`, `stats`, and a cache that supplies the
problem function and parameters for symbolic indexing.
"""
abstract type AbstractOptimizationSolution{T, N} <: AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Alias for nonlinear solutions used by steady-state solvers. A steady-state
solution represents a state `u` satisfying the nonlinear system induced by the
differential equation right-hand side, and therefore follows the
[`AbstractNonlinearSolution`](@ref) and [`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution)
contracts.
"""
const AbstractSteadyStateSolution{T, N} = AbstractNonlinearSolution{T, N}

"""
$(TYPEDEF)

Abstract interface for analytical time-series solutions. These solutions follow
the [`AbstractTimeseriesSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractTimeseriesSolution) contract and are used when the solution
values are generated from or compared against an analytical representation of
the problem. Plotting and error-calculation code may use analytical solution
metadata stored on the concrete solution or its problem.
"""
abstract type AbstractAnalyticalSolution{T, N, S} <: AbstractTimeseriesSolution{T, N, S} end

"""
$(TYPEDEF)

Abstract interface for ordinary differential equation time-series solutions.
Concrete subtypes follow the [`AbstractTimeseriesSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractTimeseriesSolution) contract and
typically provide saved states `u`, saved times `t`, interpolation data `interp`,
the original problem `prob`, the algorithm `alg`, solver `stats`, a `retcode`,
and optional analytical values, dense-output data, discrete parameter
time-series, residuals, and wrapped-solver output.
"""
abstract type AbstractODESolution{T, N, S} <: AbstractTimeseriesSolution{T, N, S} end

# Needed for plot recipes
"""
$(TYPEDEF)

Abstract interface for delay differential equation time-series solutions. These
solutions follow the [`AbstractODESolution`](@ref) contract and add delay-system
semantics through their problem, history function, and interpolation data.
"""
abstract type AbstractDDESolution{T, N, S} <: AbstractODESolution{T, N, S} end

"""
$(TYPEDEF)

Abstract interface for random ordinary differential equation time-series
solutions. These solutions follow the [`AbstractODESolution`](@ref) contract and
also carry the saved or reconstructible noise path used by the RODE, commonly
through a field or callable object such as `sol.W`.
"""
abstract type AbstractRODESolution{T, N, S} <: AbstractODESolution{T, N, S} end

"""
$(TYPEDEF)

Abstract interface for differential-algebraic equation time-series solutions.
These solutions follow the [`AbstractODESolution`](@ref) contract while
representing states that satisfy both differential and algebraic residual
conditions. Concrete subtypes should document any stored residuals,
initialization data, or consistent-initial-condition metadata they expose.
"""
abstract type AbstractDAESolution{T, N, S} <: AbstractODESolution{T, N, S} end

"""
$(TYPEDEF)

Abstract interface for PDE solutions with a saved time axis. These solutions
follow the [`AbstractTimeseriesSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractTimeseriesSolution) contract and additionally carry
discretization metadata. Concrete subtypes should provide `disc_data`,
`original_sol`, `ivdomain`, `ivs`, and `dvs` fields so downstream discretizer
packages can recover the PDE variables, domains, and original discretized solve.
Callable interpolation is discretizer-specific and should be implemented by the
package that owns the metadata type.
"""
abstract type AbstractPDETimeSeriesSolution{T, N, S, D} <:
AbstractTimeseriesSolution{T, N, S} end

"""
$(TYPEDEF)

Abstract interface for PDE solutions without a saved time axis. These solutions
follow the [`AbstractNoTimeSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractNoTimeSolution) contract and additionally carry
discretization metadata. Concrete subtypes should provide `disc_data`,
`original_sol`, `ivdomain`, `ivs`, and `dvs` fields so downstream discretizer
packages can recover the PDE variables, domains, and original discretized solve.
Callable evaluation is discretizer-specific and should be implemented by the
package that owns the metadata type.
"""
abstract type AbstractPDENoTimeSolution{T, N, S, D} <:
AbstractNoTimeSolution{T, N} end

"""
$(TYPEDEF)

Union of PDE solution interfaces, covering both
[`AbstractPDETimeSeriesSolution`](@ref) and [`AbstractPDENoTimeSolution`](@ref)
with matching element, dimension, saved-value, and discretization metadata
parameters. Dispatch on this union when code accepts either time-dependent or
time-independent PDE wrapper solutions.
"""
const AbstractPDESolution{
    T,
    N,
    S,
    D,
} = Union{
    AbstractPDETimeSeriesSolution{T, N, S, D},
    AbstractPDENoTimeSolution{T, N, S, D},
}

"""
$(TYPEDEF)

Abstract interface for time-series solutions that store sensitivity quantities.
Sensitivity solutions follow the [`AbstractTimeseriesSolution`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Solutions/#SciMLBase.AbstractTimeseriesSolution) contract,
but their saved values represent derivatives or augmented sensitivity states
rather than only the primal state. Concrete subtypes should document which
sensitivity method produced the values, how the sensitivity axes are arranged in
`u`, and whether interpolation supports derivative queries.
"""
abstract type AbstractSensitivitySolution{T, N, S} <: AbstractTimeseriesSolution{T, N, S} end

# Misc

"""
$(TYPEDEF)

Base interface for callable model-function containers used by SciML problems.

The `iip` type parameter records the in-place convention for the primary model
function and is returned by [`isinplace`](@ref). Subtypes with `iip == true`
write their result into the first argument and usually return `nothing`; subtypes
with `iip == false` return the computed value. Concrete function wrappers should
be callable with the same signature as their stored model function, and should
store optional derivative, sparsity, symbolic, and initialization metadata in
fields that the public `has_*` traits can query.

Subtypes should document the primary call signature, any auxiliary callbacks such
as Jacobians or vector-Jacobian products, the meaning of each prototype field,
and which optional callbacks must follow the same in-place convention as the
primary function. When optional data is unavailable, constructors should either
omit the field for that subtype or store `nothing` so that the corresponding
trait returns `false`.
"""
abstract type AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

Base interface for function containers that define differential equation
dynamics.

Concrete subtypes describe right-hand sides, residuals, maps, boundary-condition
systems, stochastic drift/diffusion pairs, or related decompositions used by
[`AbstractDEProblem`](@ref) subtypes. They follow the [`AbstractSciMLFunction`](@ref)
in-place contract and additionally standardize optional differential-equation
metadata such as mass matrices, analytic solutions, Jacobians, time gradients,
Jacobian-vector products, vector-Jacobian products, W-factorization callbacks,
parameter Jacobians, sparsity/coloring prototypes, symbolic systems, and
initialization data. The exact primary call signature is determined by the
concrete subtype, for example ODE functions use `f(u, p, t)` or
`f(du, u, p, t)`, while DAE functions use residual signatures involving
`du`, `u`, `p`, and `t`.
"""
abstract type AbstractDiffEqFunction{iip} <:
AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

Base interface for integral and quadrature integrand containers.

Concrete subtypes wrap scalar, array-valued, or batched integrands. Out-of-place
integrands return the integrand value, while in-place integrands write into an
output container supplied by the algorithm. In-place integrands must carry an
`integrand_prototype` so solvers can allocate correctly typed temporary storage;
batched integrands reserve their last array dimension for the batch axis.
"""
abstract type AbstractIntegralFunction{iip} <:
AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

Base interface for optimization objective containers.

Concrete subtypes wrap scalar or multi-objective cost functions together with
optional derivatives, Hessian-vector products, constraint callbacks, sparsity
prototypes, coloring metadata, observed quantities, and symbolic systems. The
`iip` parameter records whether auxiliary derivative/constraint callbacks mutate
their first argument, while the objective itself follows the documented
`OptimizationFunction` call convention.
"""
abstract type AbstractOptimizationFunction{iip} <: AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

Base interface for objects that provide delay-equation history values.

History functions are queried for state values before the initial time and for
delayed arguments during DDE/SDDE solves. Implementations should support the
call signatures required by the corresponding problem type, commonly `h(p, t)`
or `h(out, p, t)`, optional derivative queries such as `h(p, t, Val{i})`, and
indexing keywords accepted by delay solvers. Returned values must match the
state shape expected by the problem's function.
"""
abstract type AbstractHistoryFunction end

"""
$(TYPEDEF)

Compatibility hook for symbolic reaction-network containers.

SciMLBase does not implement reaction-network modeling directly. This abstract
type lets downstream packages identify reaction-network-like systems while still
using SciMLBase problem and function wrappers without requiring SciMLBase to
depend on a reaction-network package.
"""
abstract type AbstractReactionNetwork end

"""
    ADOriginator

Developer interface marker for the automatic-differentiation system that initiated a
solve derivative.

`ADOriginator` values are passed to [`_concrete_solve_adjoint`](@ref) and
[`_concrete_solve_forward`](@ref) so a sensitivity implementation can choose a rule
compatible with the outer AD system.

# Extension Rules

Packages that integrate a new AD system may define a zero-field subtype and pass an
instance only from their own solve-derivative rule. They must also provide concrete-solve
hook methods specialized on a problem, sensitivity algorithm, or originator type they
own. Do not dispatch a broad fallback on `ADOriginator`, redefine another package's
originator marker, or expose an originator value as an application-facing solver option.

The built-in markers identify ChainRules, Enzyme, ReverseDiff, Tracker, and Mooncake
contexts. They are developer API; application code should select a documented
`sensealg` and let the loaded AD integration choose the originator.
"""
abstract type ADOriginator end

"""
$(TYPEDEF)

Base interface for solver aliasing policies.

Alias specifiers are passed through the common `alias` keyword to tell a solver
whether it may keep references to problem inputs instead of copying them into
solver-owned storage. Concrete specifiers use `Union{Bool, Nothing}` fields:
`true` permits aliasing, `false` requests non-aliasing behavior, and `nothing`
delegates that decision to the solver's default. Constructors that accept
`alias = true` or `alias = false` apply that value to every aliasable field of
the concrete specifier.

Aliasing is a performance and ownership hint. A solver may still copy data when
the selected algorithm requires an internal layout or when preserving correctness
requires solver-owned storage.

## Interface

Concrete subtypes should store one field per aliasable input, named with the
`alias_` prefix and typed as `Union{Bool, Nothing}`. Problem constructors and
solver caches should treat `nothing` as "use the algorithm default" rather than
as either permission or prohibition. New problem families should document which
inputs each field controls and should provide an `alias` convenience keyword
when every stored field can share the same policy.
"""
abstract type AbstractAliasSpecifier end

"""
    ChainRulesOriginator()

Zero-field [`ADOriginator`](@ref) marking a derivative initiated by a
ChainRulesCore rule.

# Developer Interface

Pass this marker to a concrete-solve hook only from a ChainRules-backed solve rule.
Sensitivity packages may specialize hook methods on it to return a ChainRules pullback.
Application code must not construct this marker to select a sensitivity algorithm.
"""
struct ChainRulesOriginator <: ADOriginator end

"""
    EnzymeOriginator()

Zero-field [`ADOriginator`](@ref) marking a derivative initiated by Enzyme.

# Developer Interface

Pass this marker to a concrete-solve hook only from an Enzyme-backed solve rule.
Sensitivity packages may specialize hook methods on it when the primal or derivative
values require Enzyme-specific handling. Application code must not construct this
marker to select a sensitivity algorithm.
"""
struct EnzymeOriginator <: ADOriginator end

"""
    ReverseDiffOriginator()

Zero-field [`ADOriginator`](@ref) marking a derivative initiated by ReverseDiff.

# Developer Interface

Pass this marker to a concrete-solve hook only from a ReverseDiff-backed solve rule.
Sensitivity packages may specialize hook methods on it to preserve ReverseDiff tape
semantics. Application code must not construct this marker to select a sensitivity
algorithm.
"""
struct ReverseDiffOriginator <: ADOriginator end

"""
    TrackerOriginator()

Zero-field [`ADOriginator`](@ref) marking a derivative initiated by Tracker.

# Developer Interface

Pass this marker to a concrete-solve hook only from a Tracker-backed solve rule.
Sensitivity packages may specialize hook methods on it to preserve Tracker value and
gradient handling. Application code must not construct this marker to select a
sensitivity algorithm.
"""
struct TrackerOriginator <: ADOriginator end

"""
    MooncakeOriginator()

Zero-field [`ADOriginator`](@ref) marking a derivative initiated by Mooncake.

# Developer Interface

Pass this marker to a concrete-solve hook only from a Mooncake-backed solve rule.
Sensitivity packages may specialize hook methods on it to return Mooncake-compatible
derivative data. Application code must not construct this marker to select a
sensitivity algorithm.
"""
struct MooncakeOriginator <: ADOriginator end

include("initialization.jl")
include("odenlstep.jl")
include("utils.jl")
include("function_wrappers.jl")
include("despecialized_parameters.jl")
include("scimlfunctions.jl")
include("alg_traits.jl")
include("debug.jl")

"""
    unwrapped_f(f)

Return the underlying user function with any function-wrapper layers removed. When `f`
has been wrapped (e.g. by `FunctionWrapperSpecialize` specialization, which specializes
`f` to a fixed `(u, p, t)` signature via a `FunctionWrappersWrapper`), this recovers the
original unwrapped function so it can be called on other argument types. If `f` is not
wrapped, it is returned unchanged.
"""
unwrapped_f(f) = f
unwrapped_f(f::Void) = unwrapped_f(f.f)
function unwrapped_f(f::FunctionWrappersWrappers.FunctionWrappersWrapper)
    return unwrapped_f(f.fw[1].obj[])
end

"""
    specialization(f::AbstractSciMLFunction) -> Type{<:AbstractSpecialization}
    specialization(::Type{<:AbstractSciMLFunction}) -> Type{<:AbstractSpecialization}

Return the specialization marker carried by a SciML function wrapper.

Known concrete SciML function types return their stored specialization type,
such as [`AutoSpecialize`](@ref) or [`FullSpecialize`](@ref). The fallback for a
custom [`AbstractSciMLFunction`](@ref) is `FullSpecialize`, meaning generic code
must assume ordinary Julia specialization unless the type explicitly participates
in the marker interface.

Use this query instead of inspecting concrete type-parameter positions. The
result is a marker type, not an instance, and can be compared with `===`.
"""
function specialization(
        ::Union{
            ODEFunction{iip, specialize}, SDEFunction{iip, specialize},
            DDEFunction{iip, specialize}, SDDEFunction{iip, specialize},
            DAEFunction{iip, specialize}, DynamicalODEFunction{iip, specialize},
            SplitFunction{iip, specialize}, DynamicalSDEFunction{iip, specialize},
            SplitSDEFunction{iip, specialize}, DynamicalDDEFunction{iip, specialize},
            DiscreteFunction{iip, specialize}, ImplicitDiscreteFunction{iip, specialize},
            RODEFunction{iip, specialize}, NonlinearFunction{iip, specialize},
            HomotopyNonlinearFunction{iip, specialize},
            IntervalNonlinearFunction{iip, specialize}, ODEInputFunction{iip, specialize},
            BVPFunction{iip, specialize}, DynamicalBVPFunction{iip, specialize},
            IntegralFunction{iip, specialize}, BatchIntegralFunction{iip, specialize},
            IncrementingODEFunction{iip, specialize},
        }
    ) where {iip, specialize}
    return specialize
end

specialization(f::AbstractSciMLFunction) = FullSpecialize

for FunctionType in (
        ODEFunction, SDEFunction, DDEFunction, SDDEFunction, DAEFunction,
        DynamicalODEFunction, SplitFunction, DynamicalSDEFunction, SplitSDEFunction,
        DynamicalDDEFunction, DiscreteFunction, ImplicitDiscreteFunction, RODEFunction,
        NonlinearFunction, HomotopyNonlinearFunction, IntervalNonlinearFunction,
        ODEInputFunction, BVPFunction, DynamicalBVPFunction, IntegralFunction,
        BatchIntegralFunction, IncrementingODEFunction,
    )
    @eval specialization(
        ::Type{<:$FunctionType{iip, specialize}}
    ) where {iip, specialize} = specialize
end

specialization(::Type{<:AbstractSciMLFunction}) = FullSpecialize

# The second type parameter of `OptimizationFunction` is its AD type; the marker is last.
specialization(f::OptimizationFunction) = specialization(typeof(f))
const _OPTIMIZATION_FUNCTION_TYPE_PARAMS = (
    :iip, :AD, :F, :G, :FG, :H, :FGH, :HV, :C, :CJ, :CJV, :CVJ, :CH, :HP, :CJP, :CHP, :O,
    :EX, :CEX, :SYS, :LH, :LHP, :HCV, :CJCV, :CHCV, :LHCV, :ID,
)
@eval function specialization(
        ::Type{<:OptimizationFunction{$(_OPTIMIZATION_FUNCTION_TYPE_PARAMS...), S}}
    ) where {$(_OPTIMIZATION_FUNCTION_TYPE_PARAMS...), S <: AbstractSpecialization}
    return S
end

"""
$(TYPEDEF)

Compatibility supertype for ODE-like function containers that carry explicit
parameterization metadata. New implementations should generally subtype a more
specific [`AbstractODEFunction`](@ref) wrapper and expose symbolic or parameter
metadata through public fields and `SymbolicIndexingInterface` methods.
"""
abstract type AbstractParameterizedFunction{iip} <: AbstractODEFunction{iip} end

include("retcodes.jl")
include("errors.jl")
include("symbolic_utils.jl")
include("performance_warnings.jl")

include("problems/discrete_problems.jl")
include("problems/implicit_discrete_problems.jl")
include("problems/steady_state_problems.jl")
include("problems/analytical_problems.jl")
include("problems/linear_problems.jl")
include("problems/eigenvalue_problems.jl")
include("problems/nonlinear_problems.jl")
include("problems/integral_problems.jl")
include("problems/ode_problems.jl")
include("problems/rode_problems.jl")
include("problems/sde_problems.jl")
include("problems/noise_problems.jl")
include("problems/bvp_problems.jl")
include("problems/dae_problems.jl")
include("problems/dde_problems.jl")
include("problems/sdde_problems.jl")
include("problems/pde_problems.jl")
include("problems/problem_utils.jl")
include("problems/problem_traits.jl")
include("problems/problem_interface.jl")
include("problems/optimization_problems.jl")

include("clock.jl")
include("solutions/save_idxs.jl")
include("solutions/basic_solutions.jl")
include("solutions/nonlinear_solutions.jl")
include("solutions/ode_solutions.jl")
include("solutions/rode_solutions.jl")
include("solutions/optimization_solutions.jl")
include("solutions/dae_solutions.jl")
include("solutions/pde_solutions.jl")
include("solutions/solution_interface.jl")

include("ensemble/ensemble_solutions.jl")
include("ensemble/ensemble_problems.jl")
include("ensemble/basic_ensemble_solve.jl")
include("ensemble/ensemble_analysis.jl")

include("solve.jl")
include("keyword_validation.jl")
include("interpolation.jl")
include("integrator_interface.jl")
include("remake.jl")
include("callbacks.jl")

include("adapt.jl")

import PrecompileTools

PrecompileTools.@compile_workload begin
    # ODE test functions
    function lorenz(du, u, p, t)
        du[1] = 10.0(u[2] - u[1])
        du[2] = u[1] * (28.0 - u[3]) - u[2]
        du[3] = u[1] * u[2] - (8 / 3) * u[3]
    end

    function lorenz_oop(u, p, t)
        [10.0(u[2] - u[1]), u[1] * (28.0 - u[3]) - u[2], u[1] * u[2] - (8 / 3) * u[3]]
    end

    u0 = [1.0, 0.0, 0.0]
    tspan = (0.0, 1.0)

    # ODEProblem (IIP and OOP)
    prob_ode_iip = ODEProblem(lorenz, u0, tspan)
    ODEProblem(lorenz, u0, tspan, Float64[])
    prob_ode_oop = ODEProblem(lorenz_oop, u0, tspan)
    ODEProblem(lorenz_oop, u0, tspan, Float64[])

    # NonlinearProblem (IIP and OOP)
    nl_iip(res, u, p) = (res[1] = u[1]^2 - 2.0; nothing)
    nl_oop(u, p) = [u[1]^2 - 2.0]
    prob_nl_iip = NonlinearProblem(nl_iip, [1.0], nothing)
    prob_nl_oop = NonlinearProblem(nl_oop, [1.0], nothing)
    NonlinearProblem(nl_iip, [1.0])
    NonlinearProblem(nl_oop, [1.0])

    # OptimizationProblem
    opt_f = OptimizationFunction((x, p) -> sum(abs2, x))
    prob_opt = OptimizationProblem(opt_f, [1.0, 2.0], nothing)
    OptimizationProblem((x, p) -> sum(abs2, x), [1.0, 2.0])

    # IntegralProblem
    int_f = (x, p) -> x^2
    prob_int = IntegralProblem(int_f, (0.0, 1.0), nothing)
    IntegralProblem(int_f, (0.0, 1.0))

    # LinearProblem
    A = [1.0 2.0; 3.0 4.0]
    b = [1.0, 2.0]
    prob_lin = LinearProblem(A, b)
    LinearProblem(A, b, nothing)

    # SDEProblem
    g_iip(du, u, p, t) = (du .= 0.1; nothing)
    g_oop(u, p, t) = fill(0.1, length(u))
    prob_sde = SDEProblem(lorenz, g_iip, u0, tspan)
    SDEProblem(lorenz_oop, g_oop, u0, tspan)

    # DAEProblem
    dae_f(res, du, u, p, t) = (res[1] = du[1] - u[1]; nothing)
    DAEProblem(dae_f, [0.0], [1.0], (0.0, 1.0))

    # DDEProblem
    dde_f(du, u, h, p, t) = (du[1] = h(p, t - 0.1)[1]; nothing)
    h_func(p, t) = [1.0]
    DDEProblem(dde_f, [1.0], h_func, (0.0, 1.0))

    # SteadyStateProblem
    SteadyStateProblem(prob_ode_iip)
    SteadyStateProblem(prob_ode_oop)

    # DiscreteProblem
    discrete_f(du, u, p, t) = (du[1] = u[1] * 2; nothing)
    DiscreteProblem(discrete_f, [1.0], (0, 10))

    # remake for common problem types
    remake(prob_ode_iip, u0 = [2.0, 0.0, 0.0])
    remake(prob_ode_oop, u0 = [2.0, 0.0, 0.0])
    remake(prob_nl_iip, u0 = [2.0])
    remake(prob_nl_oop, u0 = [2.0])
    remake(prob_opt, u0 = [2.0, 3.0])
    remake(prob_lin, b = [2.0, 3.0])
    remake(prob_sde, u0 = [2.0, 0.0, 0.0])

    # Rebuilding a function. The problem `remake`s above keep theirs, and without these calls
    # less of the rebuild is cached, which slows the first `remake` that does replace something.
    for prob in (prob_ode_iip, prob_ode_oop, prob_nl_iip, prob_nl_oop)
        remake(prob.f; f = prob.f, initialization_data = nothing)
    end
    remake(prob_sde.f; f = prob_sde.f, g = prob_sde.g, initialization_data = nothing)

    # RODEProblem
    rode_f(du, u, p, t, W) = (du .= u .* W; nothing)
    RODEProblem(rode_f, u0, tspan)

    # BVProblem
    bvp_f(du, u, p, t) = (du[1] = u[2]; du[2] = -u[1]; nothing)
    bvp_bc(res, u, p, t) = (res[1] = u[1][1] - 1.0; res[2] = u[2][1]; nothing)
    BVProblem(bvp_f, bvp_bc, [1.0, 0.0], (0.0, 1.0))

    # SecondOrderODEProblem
    so_f(ddu, du, u, p, t) = (ddu .= -u; nothing)
    SecondOrderODEProblem(so_f, [0.0], [1.0], (0.0, 1.0))

    # SplitODEProblem
    split_f1(du, u, p, t) = (du .= u; nothing)
    split_f2(du, u, p, t) = (du .= -u; nothing)
    SplitODEProblem(SplitFunction(split_f1, split_f2), [1.0], (0.0, 1.0))

    # ImplicitDiscreteProblem
    impl_f(res, u_next, u, p, t) = (res .= u_next .- 2 .* u; nothing)
    ImplicitDiscreteProblem(impl_f, [1.0], (0, 10))

    # NonlinearLeastSquaresProblem
    nllsq_f(u, p) = [u[1]^2 - 1.0]
    NonlinearLeastSquaresProblem(nllsq_f, [1.5])

    # IntervalNonlinearProblem
    interval_f(u, p) = u^2 - 2
    IntervalNonlinearProblem(interval_f, (0.0, 2.0))

    # Callbacks
    cb_condition(u, t, integrator) = true
    cb_affect!(integrator) = nothing
    DiscreteCallback(cb_condition, cb_affect!)

    ccb_condition(u, t, integrator) = t - 0.5
    ccb_affect!(integrator) = nothing
    ContinuousCallback(ccb_condition, ccb_affect!)

    cb = DiscreteCallback(cb_condition, cb_affect!)
    ccb = ContinuousCallback(ccb_condition, ccb_affect!)
    CallbackSet(cb, ccb)
end

"""
    discretize(sys, discretizer, args...; kwargs...)

Transform a symbolic or high-level problem description into a solver-ready
problem.

Discretizer packages implement `SciMLBase.discretize` for the system/problem
types and discretization algorithms they own. A method should return an
[`AbstractSciMLProblem`](@ref) or another documented problem type accepted by
the intended solver. Implementations should document the accepted input system
type, the meaning of `discretizer`, the generated problem family, forwarded
problem-construction keywords, and any metadata needed to map numerical
solutions back to the original variables and domains.

Use [`symbolic_discretize`](@ref) when the caller needs a diagnostic or symbolic
view of the discretized system rather than the solver-ready problem.
"""
function discretize end

"""
    symbolic_discretize(sys, discretizer, args...; kwargs...)

Return a symbolic or diagnostic representation of a discretization.

Discretizer packages implement `SciMLBase.symbolic_discretize` when they can
expose lowered equations, operators, grids, boundary-condition handling, or other
intermediate artifacts without constructing only the final solver-ready problem.
The result should correspond to the same mathematical discretization used by
[`discretize`](@ref), but may preserve additional information useful for
inspection, debugging, code generation, or downstream transformations. Its type
is package-defined and need not subtype a symbolic-system abstraction.
"""
function symbolic_discretize end

"""
    isfunctionwrapper(x) -> Bool

Return whether `x` is a low-level type-restricting callable wrapper used by a
SciML specialization path.

Wrapper-provider packages should extend this predicate for their concrete wrapper
types. The default is `false`. Most model transformations should use
[`unwrapped_f`](@ref), which recursively handles supported wrapper layers,
instead of branching on this predicate directly.
"""
isfunctionwrapper(x) = false

"""
    wrapfun_oop(f, inputs)

Wrap an out-of-place callable `f` for the concrete argument values in `inputs`.

This is an extension hook for packages that provide the callable-wrapper backend
used by [`AutoSpecialize`](@ref) or [`FunctionWrapperSpecialize`](@ref).
`inputs` contains representative values in the same order as a call to `f`; the
returned callable must accept that concrete signature and return the same type as
`f(inputs...)`. Implementations may support additional precompiled signatures.

The original callable must remain recoverable through [`unwrapped_f`](@ref).
Calling this hook without loading a package that implements the requested wrapper
path is unsupported.
"""
function wrapfun_oop end

"""
    wrapfun_iip(f, inputs)
    wrapfun_iip(f, inputs, ::Val{chunksize})

Wrap an in-place callable `f` for the concrete argument values in `inputs`.

This is an extension hook for packages that provide the callable-wrapper backend
used by [`AutoSpecialize`](@ref) or [`FunctionWrapperSpecialize`](@ref).
`inputs` contains representative values in the same order as a call to `f`, such
as `(du, u, p, t)` for an ODE right-hand side. The returned callable must support
that signature and preserve the in-place convention that its return value is
ignored.

The optional `Val{chunksize}` form lets AD-aware implementations install matching
dual-number signatures. Implementations may support additional precompiled
signatures, and the original callable must remain recoverable through
[`unwrapped_f`](@ref). Calling this hook without loading a package that implements
the requested wrapper path is unsupported.
"""
function wrapfun_iip end

"""
    unwrap_fw(wrapper)

Return the callable stored directly inside one low-level function wrapper.

Wrapper-provider packages implement this hook for their raw wrapper types. It
removes one wrapper layer and is mainly useful while implementing specialization
backends. General solver and analysis code should prefer [`unwrapped_f`](@ref),
which recursively removes the wrapper forms known to SciMLBase.
"""
function unwrap_fw end

export ReturnCode

export isinplace

export solve, solve!, init, step!, discretize, symbolic_discretize

export LinearProblem, LinearSolution, IntervalNonlinearProblem,
    IntegralProblem, IntegralSolution, SampledIntegralProblem,
    OptimizationProblem, OptimizationSolution,
    ConvexOptimizationProblem

export EigenvalueProblem, EigenvalueSolution, EigenvalueTarget

export NonlinearProblem, NonlinearSolution,
    SCCNonlinearProblem, NonlinearLeastSquaresProblem, HomotopyProblem

export DiscreteProblem, ImplicitDiscreteProblem
export SteadyStateProblem, SteadyStateSolution
export NoiseProblem
export ODEProblem, ODESolution
export DynamicalODEFunction,
    DynamicalODEProblem,
    SecondOrderODEProblem, SplitFunction, SplitODEProblem
export SplitSDEProblem
export DynamicalSDEFunction, DynamicalSDEProblem
export RODEProblem, RODESolution, SDEProblem
export DAEProblem, DAESolution
export DDEProblem
export DynamicalDDEFunction, DynamicalDDEProblem,
    SecondOrderDDEProblem
export SDDEProblem
export PDEProblem, PDETimeSeriesSolution, PDENoTimeSolution
export IncrementingODEProblem

export BVProblem, TwoPointBVProblem, SecondOrderBVProblem, TwoPointSecondOrderBVProblem

export remake

export ODEFunction, DiscreteFunction, ImplicitDiscreteFunction, SplitFunction, DAEFunction,
    DDEFunction, SDEFunction, SplitSDEFunction, RODEFunction, SDDEFunction,
    IncrementingODEFunction, NonlinearFunction, HomotopyNonlinearFunction,
    IntervalNonlinearFunction, BVPFunction,
    TwoPointBVPFunction, TwoPointDynamicalBVPFunction,
    DynamicalBVPFunction, IntegralFunction, BatchIntegralFunction, ODEInputFunction

export OptimizationFunction, MultiObjectiveOptimizationFunction

export CheckInit

export EnsembleThreads, EnsembleDistributed, EnsembleSplitThreads, EnsembleSerial,
    EnsembleContext

export EnsembleAnalysis, EnsembleSummary


export addat!, get_tmp_cache,
    full_cache, user_cache, u_cache, du_cache,
    rand_cache, ratenoise_cache,
    resize_non_user_cache!, deleteat_non_user_cache!, addat_non_user_cache!,
    terminate!,
    add_tstop!, has_tstop, first_tstop, pop_tstop!,
    add_saveat!, set_abstol!,
    set_reltol!, get_du, get_du!, get_dt, get_proposed_dt, set_proposed_dt!,
    derivative_discontinuity!, u_modified!, savevalues!, reinit!, auto_dt_reset!, set_t!,
    set_u!, check_error, change_t_via_interpolation!, addsteps!,
    isdiscrete, reeval_internals_due_to_modification!,
    has_rng, get_rng, set_rng!, supports_solve_rng

export ContinuousCallback, DiscreteCallback, CallbackSet, VectorContinuousCallback

export Clocks, TimeDomain, is_discrete_time_domain, isclock, issolverstepclock, iscontinuous

export ODEAliasSpecifier, LinearAliasSpecifier

# Reexported SciMLOperators operator interface. `jac_prototype`,
# `SplitFunction`/`SplitODEProblem` and `IncrementingODEProblem` are all documented in
# terms of these operators, so `using SciMLBase` has to supply them for that documented
# use to work. The names are owned and documented by SciMLOperators; the `SciMLOperators`
# binding is reexported too, which is how the non-exported abstract types
# (`SciMLOperators.AbstractSciMLOperator` and friends) stay reachable.
#
# The same list lives in two other places and must be kept in sync with both: the
# rendered docs page docs/src/interfaces/Reexported_API.md, and `reexports_allow` in
# test/qa/qa.jl, which asserts the two agree.
export SciMLOperators
export AddVector, AffineOperator, BlockDiagonalOperator, DiagonalOperator,
    FunctionOperator, IdentityOperator, InvertibleOperator, MatrixOperator,
    NullOperator, ScalarOperator, TensorProductOperator, TensorSumOperator
export cache_operator, concretize, has_adjoint, has_concretization, has_exp, has_expmv,
    has_expmv!, has_ldiv, has_ldiv!, has_mul, has_mul!, isconstant, isconvertible,
    iscached, islinear, issquare, kronsum, update_coefficients, update_coefficients!

# Public traits

@public has_init, has_step, successful_retcode

# Abstract interface types
@public AbstractSciMLProblem, AbstractSciMLSolution, AbstractDEAlgorithm,
    AbstractODEProblem, AbstractODEAlgorithm, AbstractNonlinearProblem,
    AbstractDynamicalODEProblem, AbstractIntegralAlgorithm,
    AbstractIntervalNonlinearAlgorithm, AbstractOptimizationAlgorithm,
    AbstractBVPAlgorithm, AbstractSecondOrderODEAlgorithm, AbstractAliasSpecifier

# Solution / problem support types
@public NLStats, NullParameters, DespecializedParameters, AbstractSpecialization, AutoSpecialize,
    AbstractOptimizationCache, DefaultOptimizationCache, OptimizationStats,
    AbstractDEOptions, ODENLStepData

# Core functions
@public build_solution, build_linear_solution, build_eigenvalue_solution, numargs,
    unwrap_parameters, invoke_with_despecialized_parameters

# Solver problem-concretization extension API
@public get_concrete_p, get_concrete_u0, isconcreteu0, promote_u0,
    get_concrete_problem, check_prob_alg_pairing, KeywordArgError, keyword_arg_silent,
    @add_kwonly

# Problem-class keyword validation
@public checkkwargs, can_honor, KeywordVerbosity, keyword_class, keyword_status

# SciMLFunction derivative traits
@public has_jac, has_jvp, has_vjp, has_tgrad, has_analytic, has_reinit,
    has_initialization_data, has_stats, has_sys, has_paramjac, has_vjp_p, has_observed

# Function-argument validation errors
@public FunctionArgumentsError, TooFewArgumentsError, TooManyArgumentsError

# Abstract problem types
@public AbstractDEProblem, AbstractDAEProblem, AbstractSDEProblem, AbstractDDEProblem,
    AbstractDiscreteProblem, AbstractNoiseProblem, AbstractJumpProblem,
    AbstractEnsembleProblem, AbstractLinearProblem, AbstractEigenvalueProblem,
    AbstractIntervalNonlinearProblem, AbstractIntegralProblem,
    AbstractOptimizationProblem, AbstractDynamicOptProblem,
    AbstractConstantLagDDEProblem, AbstractSecondOrderODEProblem,
    AbstractConstantLagSDDEProblem, AbstractPDEProblem

# Abstract algorithm types
@public AbstractSciMLAlgorithm, AbstractNonlinearAlgorithm, AbstractDAEAlgorithm,
    AbstractSDEAlgorithm, AbstractLinearAlgorithm, AbstractRODEAlgorithm,
    AbstractSteadyStateAlgorithm, AbstractSDDEAlgorithm, BasicEnsembleAlgorithm,
    EnsembleAlgorithm, AbstractSensitivityAlgorithm,
    AbstractOverloadingSensitivityAlgorithm, AbstractForwardSensitivityAlgorithm,
    AbstractAdjointSensitivityAlgorithm, AbstractSecondOrderSensitivityAlgorithm,
    AbstractShadowingSensitivityAlgorithm

# Abstract integrator types
@public DEIntegrator, AbstractODEIntegrator, AbstractSDEIntegrator,
    AbstractRODEIntegrator, AbstractDDEIntegrator, AbstractDAEIntegrator,
    AbstractSteadyStateIntegrator, AbstractSecondOrderODEIntegrator

# Abstract solution types
@public AbstractNoiseProcess, AbstractEnsembleSolution, AbstractNoTimeSolution,
    AbstractLinearSolution, AbstractEigenvalueSolution, AbstractNonlinearSolution,
    AbstractIntegralSolution, AbstractOptimizationSolution,
    AbstractSteadyStateSolution, AbstractAnalyticalSolution, AbstractODESolution,
    AbstractDDESolution, AbstractRODESolution, AbstractDAESolution,
    AbstractPDETimeSeriesSolution, AbstractPDENoTimeSolution, AbstractPDESolution,
    AbstractSensitivitySolution

# Abstract function types
@public AbstractDiffEqFunction, AbstractODEFunction, AbstractSciMLFunction,
    AbstractDAEFunction, AbstractRODEFunction, AbstractDiscreteFunction,
    AbstractNonlinearFunction, AbstractIntervalNonlinearFunction,
    AbstractIntegralFunction, AbstractOptimizationFunction, AbstractODEInputFunction,
    AbstractBVPFunction, AbstractParameterizedFunction

# Algorithm / problem traits
@public isadaptive, allowscomplex, allows_arbitrary_number_types, isautodifferentiable,
    problem_type, is_diagonal_noise, forwarddiffs_model, forwarddiffs_model_time,
    forwarddiff_chunksize, has_lazy_interpolation, has_global_error, allows_late_binding_tstops,
    supports_opt_cache_interface, alg_order, allowsbounds, requiresbounds,
    allowsconstraints, requiresconstraints, requiresgradient, allowsfg,
    requireshessian, allowsfgh, requiresconsjac, allowsconsjvp, allowsconsvjp,
    requiresconsjvp, requiresconsvjp, requiresconshess, requireslagh, allowscallback,
    allows_non_wiener_noise, requires_additive_noise, AbstractAlgSpec, ODEAlgSpec, SDEAlgSpec, NonlinearAlgSpec,
    OptimizationAlgSpec, LinearAlgSpec,
    alg_spec

# Initialization algorithms and interface
@public NoInit, OverrideInit, get_initial_values, is_overdetermined_initialization
@public OverrideInitData

# Solution / integrator interface
@public DEStats, check_error!, promote_tspan, set_ut!, get_sol, done, postamble!

# Versioned solver-author extension API. These names are deliberately not exported:
# application code should use the user-facing solve and solution interfaces instead.
@public enable_interpolation_sensitivitymode, get_root_indp, has_initializeprob,
    late_binding_update_u0_p, strip_interpolation, unitfulvalue, value, last_step_failed,
    @def, _unwrap_val

# Versioned symbolic-system and input-preparation extension API
@public RemakeInitializationDataContext, remake_initialization_data,
    LateBindingUpdateU0PContext, detect_cycles, get_updated_symbolic_problem,
    SymbolicLinearInterface, get_new_A_b, widen_bounded_type_params,
    prepare_initial_state, prepare_function

# Problem types and alias specifiers
@public ImmutableODEProblem, ImmutableNonlinearProblem, NonlinearAliasSpecifier
@public AbstractAliasSpecifier, AnalyticalAliasSpecifier, SteadyStateAliasSpecifier,
    ImplicitDiscreteAliasSpecifier, DAEAliasSpecifier, DDEAliasSpecifier,
    SDDEAliasSpecifier, BVPAliasSpecifier, OptimizationAliasSpecifier,
    IntegralAliasSpecifier, DiscreteAliasSpecifier

# Steady-state / problem support types
@public AbstractSteadyStateProblem, StandardODEProblem, StandardDDEProblem,
    StandardDAEProblem, StandardNonlinearProblem, StandardBVProblem,
    StandardSecondOrderBVProblem, AbstractSplitODEProblem, AbstractDynamicalDDEProblem

# Abstract solution / discretization types
@public AbstractTimeseriesSolution, AbstractDiscretization, AbstractDiscretizationMetadata,
    AbstractDifferentiableDiscretizationMetadata

# Interpolation types
@public AbstractDiffEqInterpolation, ConstantInterpolation, LinearInterpolation,
    HermiteInterpolation, BasicInterpolation, SensitivityInterpolation

# Interpolation / symbolic / solution interface
@public interp_summary, getindepsym, getindepsym_defaultt,
    calculate_solution_errors!, initialize_dae!, symbolic_interpolation,
    has_symbolic_idxs
@public get_saved_subsystem, SavedSubsystem, get_saved_state_idxs,
    SavedSubsystemWithFallback, get_save_idxs_and_saved_subsystem,
    create_parameter_timeseries_collection, get_saveable_values, save_discretes!,
    wrap_sol, pde_index_cotangent, pde_call_cotangent

# Automatic differentiation markers
@public NoAD

# Versioned automatic-differentiation concrete-solve extension API. These names are
# deliberately not exported: application code selects a documented `sensealg` instead.
@public ADOriginator, ChainRulesOriginator, EnzymeOriginator, ReverseDiffOriginator,
    TrackerOriginator, MooncakeOriginator, set_mooncakeoriginator_if_mooncake,
    _concrete_solve_adjoint, _concrete_solve_forward

# Function-wrapper / solution interface helpers
@public unwrapped_f, specialization, solution_new_retcode, sensitivity_solution
@public parameterless_type, updated_u0_p, isdenseplot, plottable_indices
@public isfunctionwrapper, wrapfun_oop, wrapfun_iip, unwrap_fw

# Low-level solver-author extension entry points
@public __solve, __init

# Round 5: DDE/SDE/RODE/BVP solver-author extension API
# Abstract problem types solver packages subtype/dispatch on
@public AbstractBVProblem, AbstractRODEProblem, AbstractSDDEProblem

# Abstract algorithm / initialization-algorithm supertypes
@public AbstractDDEAlgorithm, DAEInitializationAlgorithm

# Abstract function types
@public AbstractDDEFunction, AbstractSDEFunction, AbstractSDDEFunction

# History function interface for delay equations
@public AbstractHistoryFunction

# Abstract integrator / solution types
@public AbstractSDDEIntegrator, AbstractODESolution

# Abstract solver cache supertype
@public DECache

# Specialization markers
@public FullSpecialize, NoSpecialize, FunctionWrapperSpecialize, AutoDespecialize,
    AutoRespecialize, AutoDePSpecialize

# SDE interpretation trait
@public AlgorithmInterpretation, alg_interpretation

# Clock interface
@public AbstractClock, ContinuousClock, PeriodicClock, SolverStepClock, EventClock,
    Continuous, Clock, iseventclock, first_clock_tick_time, IndexedClock,
    canonicalize_indexed_clock

# Callback interface
@public DECallback, AbstractContinuousCallback, AbstractDiscreteCallback,
    RootfindOpt, NoRootFind, LeftRootFind, RightRootFind,
    split_callbacks, save_final_discretes!, save_discretes_if_enabled!

# Ensemble interface
@public AbstractEnsembleEstimator, WeightedEnsembleProblem,
    DEFAULT_PROB_FUNC, DEFAULT_OUTPUT_FUNC, DEFAULT_REDUCTION,
    generate_sim_seeds, default_rng_func, WeightedEnsembleSolution,
    calculate_ensemble_errors

# AD / sensitivity function wrappers
@public TimeDerivativeWrapper, TimeGradientWrapper, UDerivativeWrapper, UJacobianWrapper,
    ParamJacobianWrapper, JacobianWrapper, Void

# Problem alias specifiers
@public RODEAliasSpecifier, SDEAliasSpecifier


end
