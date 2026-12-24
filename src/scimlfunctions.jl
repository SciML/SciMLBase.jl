const RECOMPILE_BY_DEFAULT = true

"""
$(TYPEDEF)

Base interface for marker types that control how SciML function wrappers retain,
erase, or type-restrict their callable fields.

Specialization markers are passed as types, not values, usually as the second
explicit parameter after the in-place flag:

```julia
ODEFunction{iip, specialize}(f)
ODEProblem{iip, specialize}(f, u0, tspan, p)
```

Concrete SciML function types store the marker in their type parameters. Query it
with [`specialization`](@ref) instead of relying on a particular parameter
position. Problem construction and `remake` should preserve an explicitly chosen
marker unless the caller requests a different function representation.

The built-in markers are [`AutoSpecialize`](@ref), [`AutoDespecialize`](@ref),
[`AutoRespecialize`](@ref), [`NoSpecialize`](@ref),
[`FunctionWrapperSpecialize`](@ref), and [`FullSpecialize`](@ref). Their behavior is
implemented jointly by SciMLBase constructors and downstream solver packages: a marker
alone does not automatically erase types or install callable wrappers. New
`AbstractSpecialization` subtypes therefore require explicit support in every function
constructor and solver path that is expected to honor them.

Solver and transformation code must not assume that a type-restricted wrapped
callable accepts new state, time, parameter, or AD types. Use
[`unwrapped_f`](@ref) before calling it with a signature outside the documented
wrapper set, then reconstruct a suitable SciML function, commonly with
`FullSpecialize` for AD transformations.
"""
abstract type AbstractSpecialization end

"""
$(TYPEDEF)

The default specialization level for problem functions. `AutoSpecialize` asks
the selected solver path to reuse compilation where it has a supported
type-erasure or callable-wrapping strategy, while falling back to ordinary full
specialization elsewhere.

For the common in-place ODE path, wrapping is applied shortly before solving so
`prob.f` remains convenient to inspect and the solver can reuse precompiled code
across compatible model functions. Other problem families may implement their
own AutoSpecialize strategy; for example, nonlinear solvers can install wrappers
suited to their residual signatures. The exact supported state, parameter, time,
callback, and AD types are therefore part of the concrete solver's contract.

## Note About Benchmarking and Runtime Optimality

It is recommended that `AutoSpecialize` is not used in benchmarking because
callable wrapping can affect runtime. Its primary goal is lower latency for REPL
and application workflows. Use [`FullSpecialize`](@ref) when measuring peak
runtime or when repeatedly solving inside a long-running optimization loop.

## Limitations of `AutoSpecialize`

Support is solver-specific, but common restrictions are:

  - Only signatures precompiled or installed by the solver's wrapper path can
    reuse compilation. Unsupported problem forms fall back to full specialization.
  - Type-restricted wrappers require concrete compatible state, parameter, time,
    and return types. Unitful or unusual array types may disable wrapping when the
    solver cannot construct matching signatures.
  - Operators such as `AbstractSciMLOperator` are generally left unwrapped because
    they provide their own callable and update interfaces.
  - AD paths must either install wrapper signatures for their dual types and chunk
    sizes or reconstruct the problem around [`unwrapped_f`](@ref). Sensitivity
    packages commonly choose the latter for tracked, dual, or Enzyme values.
  - Compilation reuse only exists for argument combinations that downstream solver
    packages precompile. Common defaults cover `Vector{Float64}` state,
    `Float64` time, and `Vector{Float64}` or `NullParameters` parameters.

Cases where automatic wrapping is disabled are equivalent to `FullSpecialize`.

## Example

```julia
f(du, u, p, t) = (du .= u)

# Note this is the same as ODEProblem(f, [1.0], (0.0,1.0))
# If no preferences are set
ODEProblem{true, SciMLBase.AutoSpecialize}(f, [1.0], (0.0, 1.0))
```
"""
struct AutoSpecialize <: AbstractSpecialization end

"""
$(TYPEDEF)

`AutoDespecialize` asks supported solver paths to store `p` in a
[`DespecializedParameters`](@ref) container. [`AutoSpecialize`](@ref) retains its existing
function-specialization behavior and does not select this parameter container. The
container has a stable outer type and stores the original parameter object in an `Any`
field, so solver compilation can be reused across parameter-container types. Built-in
SciML function containers cross a dynamic function barrier before calling model code,
where the original concrete parameter object is recovered.

This policy accepts arbitrary parameter objects and does not impose the opaque-container
constraints of [`AutoRespecialize`](@ref). The tradeoff is dynamic dispatch at the model
function barrier. Transformations such as parameter AD may call
[`unwrap_parameters`](@ref) and reconstruct a concretely parameterized problem when
needed. Symbolic and modeling packages must forward their parameter interfaces through
`DespecializedParameters` for indexed access to remain available.

Support is solver-specific. A solver without an `AutoDespecialize` path may fall back to
ordinary specialization without wrapping `p`.

## Example

```julia
struct MyParameters
    rate::Float64
end
f(du, u, p, t) = (du .= -p.rate .* u)
ODEProblem{true, SciMLBase.AutoDespecialize}(
    f, [1.0], (0.0, 1.0), MyParameters(2.0)
)
```
"""
struct AutoDespecialize <: AbstractSpecialization end

"""
$(TYPEDEF)

`NoSpecialize` forces SciMLFunctions to not specialize on the types
of functions wrapped within it. This ultimately contributes to a
form such that every `prob.f` type is the same, meaning compilation
caches are fully reused, with the downside of losing runtime performance.
`NoSpecialize` is the form that most fully trades off runtime for compile
time. Unlike `AutoSpecialize`, `NoSpecialize` can be used with any
`SciMLFunction`.

## Example

```julia
f(du, u, p, t) = (du .= u)
ODEProblem{true, SciMLBase.NoSpecialize}(f, [1.0], (0.0, 1.0))
```
"""
struct NoSpecialize <: AbstractSpecialization end

"""
$(TYPEDEF)

`FunctionWrapperSpecialize` is an eager wrapping choice which
performs callable wrapping during problem construction.
This performs the function wrapping at the earliest possible point,
giving the best compile-time vs runtime performance, but with the
difficulty that any usage of `prob.f` needs to account for the
function wrapper's presence. While useful as a performance reference, this method
has interoperability costs: nonstandard solvers and analyses must unwrap and
reconstruct the callable when state, parameter, time, or AD types change. It is
therefore not the default, and the usually small compile-time difference from
`AutoSpecialize` rarely justifies the stricter callable contract in application
code.

## Limitations of `FunctionWrapperSpecialize`

`FunctionWrapperSpecialize` has the type-compatibility limitations of
`AutoSpecialize`, plus the following stricter rules:

  - `prob.f` is directly specialized to the types of `(u,p,t)`, and any usage
    of `prob.f` on other types first requires using
    `SciMLBase.unwrapped_f(prob.f)` to remove the function wrapper.
  - Prefer a problem constructor such as
    `ODEProblem{iip, FunctionWrapperSpecialize}`, because it has the representative
    `u`, `p`, and `t` values needed to define wrapper signatures.
  - Constructing a SciML function directly with this marker requires an already
    wrapped callable. Solver-integration packages use [`wrapfun_iip`](@ref) or
    [`wrapfun_oop`](@ref) for this purpose; passing a bare callable when its input
    types are unavailable is an error.

## Example

```julia
f(du, u, p, t) = (du .= u)
ODEProblem{true, SciMLBase.FunctionWrapperSpecialize}(f, [1.0], (0.0, 1.0))
```
"""
struct FunctionWrapperSpecialize <: AbstractSpecialization end

"""
$(TYPEDEF)

`FullSpecialize` is an eager specialization choice which
directly types the `AbstractSciMLFunction` struct to match the type
of the model `f`. This forces recompilation of the solver on each
new function type `f`, leading to the most compile times with the
benefit of having the best runtime performance.

`FullSpecialize` should be used in all cases where top runtime performance
is required, such as in long-running simulations and benchmarking.

## Example

```julia
f(du, u, p, t) = (du .= u)
ODEProblem{true, SciMLBase.FullSpecialize}(f, [1.0], (0.0, 1.0))
```
"""
struct FullSpecialize <: AbstractSpecialization end

"""
$(TYPEDEF)

`AutoRespecialize` extends
[`AutoSpecialize`](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#specialization_levels)
by additionally
*de-specializing the parameter object*. Solver paths with a supported
opaque-parameter strategy pack an `isbits`, non-`NullParameters` `p` into a
fixed-type opaque container (e.g. `RespecializeParams.OpaqueParams`) and
install callable wrappers whose signatures carry the opaque container type in
the `p` slot instead of `typeof(p)`. The concretized problem type — and with
it the solver's compilation — then becomes independent of the user's
parameter struct type, so a single compiled (and precompiled) solve is shared
across all `isbits` parameter types. Inside the user's `f`, `p` is recovered
at its original concrete type via a type-stable, allocation-free unpack, so
the model function itself remains fully specialized.

`AutoRespecialize` is the recommended choice for latency-sensitive workflows
that construct many problems with differently-typed parameter structs
(parameter studies over configuration structs, package test suites,
teaching setups).

Support is solver-specific, like all specialization levels. Where a solver
path has no opaque-parameter strategy — or where `p` is not `isbits` or is
`NullParameters` — behavior falls back to plain `AutoSpecialize`. Solvers
that apply the packing keep the opaque container in the concretized problem
(e.g. `sol.prob.p`), since installed wrappers may be re-invoked with it;
consult the solver's documentation for how to recover the original value.

## Example

```julia
struct MyParams
    k::Float64
end
f(du, u, p, t) = (du .= p.k .* u)
ODEProblem{true, SciMLBase.AutoRespecialize}(f, [1.0], (0.0, 1.0), MyParams(2.0))
```
"""
struct AutoRespecialize <: AbstractSpecialization end

"""
    AutoDePSpecialize

Deprecated name for [`AutoRespecialize`](@ref). New code should use
`AutoRespecialize`.
"""
const AutoDePSpecialize = AutoRespecialize

specstring = Preferences.@load_preference("SpecializationLevel", "AutoSpecialize")
if specstring ∉
        (
        "NoSpecialize", "FullSpecialize", "AutoSpecialize", "FunctionWrapperSpecialize",
        "AutoDespecialize", "AutoRespecialize", "AutoDePSpecialize",
    )
    error("SpecializationLevel preference $specstring is not in the allowed set of choices (NoSpecialize, FullSpecialize, AutoSpecialize, FunctionWrapperSpecialize, AutoDespecialize, AutoRespecialize, AutoDePSpecialize).")
end

const DEFAULT_SPECIALIZATION = getproperty(SciMLBase, Symbol(specstring))

function DEFAULT_OBSERVED(sym, u, p, t)
    error("Indexing symbol $sym is unknown.")
end

function DEFAULT_OBSERVED_NO_TIME(sym, u, p)
    error("Indexing symbol $sym is unknown.")
end

function DEFAULT_POLYNOMIALIZE(u, p)
    return u
end

function DEFAULT_UNPOLYNOMIALIZE(u, p)
    return (u,)
end

function Base.summary(io::IO, prob::AbstractSciMLFunction)
    type_color, no_color = get_colorizers(io)
    return print(
        io,
        type_color, nameof(typeof(prob)),
        no_color, ". In-place: ",
        type_color, isinplace(prob),
        no_color
    )
end

const NONCONFORMING_FUNCTIONS_ERROR_MESSAGE = """
Nonconforming functions detected. If a model function `f` is defined
as in-place, then all constituent functions like `jac` and `paramjac`
must be in-place (and vice versa with out-of-place). Detected that
some overloads did not conform to the same convention as `f`.
"""

struct NonconformingFunctionsError <: Exception
    nonconforming::Vector{String}
end

function Base.showerror(io::IO, e::NonconformingFunctionsError)
    println(io, NONCONFORMING_FUNCTIONS_ERROR_MESSAGE)
    print(io, "Nonconforming functions: ")
    return printstyled(io, e.nonconforming; bold = true, color = :red)
end

const INTEGRAND_MISMATCH_FUNCTIONS_ERROR_MESSAGE = """
Nonconforming functions detected. If an integrand function `f` is defined
as out-of-place (`f(u,p)`), then no integrand_prototype can be passed into the
function constructor. Likewise if `f` is defined as in-place (`f(out,u,p)`), then
an integrand_prototype is required. Either change the use of the function
constructor or define the appropriate dispatch for `f`.
"""

struct IntegrandMismatchFunctionError <: Exception
    iip::Bool
    integrand_passed::Bool
end

function Base.showerror(io::IO, e::IntegrandMismatchFunctionError)
    println(io, INTEGRAND_MISMATCH_FUNCTIONS_ERROR_MESSAGE)
    print(io, "Mismatch: IIP=")
    printstyled(io, e.iip; bold = true, color = :red)
    print(io, ", Integrand passed=")
    return printstyled(io, e.integrand_passed; bold = true, color = :red)
end

"""
$(TYPEDEF)

Interface for ODE right-hand-side containers.

Subtypes represent equations of the form `du/dt = f(u, p, t)` or mass-matrix
variants `M * du/dt = f(u, p, t)`. They should support either
`f(du, u, p, t)` for in-place functions or `f(u, p, t)` for out-of-place
functions according to the `iip` type parameter. Optional callbacks such as
`jac`, `tgrad`, `jvp`, `vjp`, `Wfact`, `Wfact_t`, `paramjac`, and `vjp_p`
must follow the same in-place convention as the primary function when present.
Mass matrices, Jacobian prototypes, sparsity patterns, color vectors, symbolic
systems, observed quantities, and initialization data are exposed through fields
on concrete wrappers such as `ODEFunction`, `SplitFunction`, and
`DynamicalODEFunction`.
"""
abstract type AbstractODEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of an ODE function `f`, defined by:

```math
M \\frac{du}{dt} = f(u,p,t)
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
ODEFunction{iip, specialize}(
    f;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    vjp_p = __has_vjp_p(f) ? f.vjp_p : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)

ODEFunction{iip,specialize}(f::ODEFunction; kwargs...)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,p,t)` or `du = f(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

The fully parameterized constructor can also change the specialization of an existing
`ODEFunction`. It preserves the stored callable and fields, with keyword arguments taking
priority. Converting to `AutoSpecialize`, `AutoDespecialize`, or `AutoRespecialize` widens
the bounded initialization and nonlinear-step metadata types so model-specific metadata
does not defeat compilation reuse. Construction from a raw callable retains concrete
metadata types.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  It must support the operations required by the selected differentiation and linear solver.
  The default is `nothing`, which means a dense Jacobian. Solvers may copy, allocate a similar
  object, or convert the prototype, so callers must not rely on object identity or aliasing.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `vjp_p(Jpv,v,u,p,t)` or `Jpv=vjp_p(v,u,p,t)`: returns the parameter adjoint derivative
  ``\\frac{df}{dp}^∗ v``, i.e. the vector-Jacobian product with respect to parameters. This
  avoids materializing the full parameter Jacobian when only the VJP is needed (e.g. in adjoint
  sensitivity analysis). When not provided, falls back to `paramjac` or AD-based computation.
- `colorvec`: a column-color vector compatible with the selected sparse differentiation
  backend and the sparsity pattern of `jac_prototype`. This can accelerate Jacobian
  construction with finite differences or automatic differentiation. Defaults to `nothing`,
  which lets the selected backend compute coloring when required.
## iip: In-Place vs Out-Of-Place

`iip` is the optional boolean for determining whether a given function is written to
be used in-place or out-of-place. In-place functions are `f!(du,u,p,t)` where the return
is ignored, and the result is expected to be mutated into the value of `du`. Out-of-place
functions are `du=f(u,p,t)`.

Normally, this is determined automatically by looking at the method table for `f` and seeing
the maximum number of arguments in available dispatches. For this reason, the constructor
`ODEFunction(f)` generally works (but is type-unstable). However, for type-stability or
to enforce correctness, this option is passed via `ODEFunction{true}(f)`.

## specialize: Controlling Compilation and Specialization

The `specialize` parameter controls the specialization level of the ODEFunction
on the function `f`. This allows for a trade-off between compile and run time performance.
The available specialization levels are:

* `SciMLBase.AutoSpecialize`: this form performs a lazy function wrapping on the
  functions of the ODE in order to stop recompilation of the ODE solver, but allow
  for the `prob.f` to stay unwrapped for normal usage. This is the default specialization
  level and strikes a balance in compile time vs runtime performance.
* `SciMLBase.FullSpecialize`: this form fully specializes the `ODEFunction` on the
  constituent functions that make its fields. As such, each `ODEFunction` in this
  form is uniquely typed, requiring re-specialization and compilation for each new
  ODE definition. This form has the highest compile-time at the cost of being the
  most optimal in runtime. This form should be preferred for long-running calculations
  (such as within optimization loops) and for benchmarking.
* `SciMLBase.NoSpecialize`: this form fully unspecializes the function types in the ODEFunction
  definition by using an `Any` type declaration. As a result, it can result in reduced runtime
  performance, but is the form that induces the least compile-time.
* `SciMLBase.FunctionWrapperSpecialize`: this is an eager function wrapping form. It is
  unsafe with many solvers, and thus is mostly used for development testing.

For more details, see [Specialization Levels](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#specialization_levels).

## Fields

The fields of the ODEFunction type directly match the names of the inputs.

## More Details on Jacobians

The following example creates an inplace `ODEFunction` whose Jacobian is a `Diagonal`:

```julia
using LinearAlgebra
f = (du, u, p, t) -> du .= t .* u
jac = (J, u, p, t) -> (J[1, 1] = t; J[2, 2] = t; J)
jp = Diagonal(zeros(2))
fun = ODEFunction(f; jac, jac_prototype = jp)
```

The prototype declares Jacobian shape, element type, and structure. It must support
the operations required by the selected differentiation and linear solver, including
writes for an in-place `jac` and any multiplication, diagonal-shift, or factorization
operations that solver performs. Solvers may copy, allocate with `similar`, or convert
the prototype, so code must not rely on its object identity or aliasing behavior.

When `jac_prototype` is an `AbstractSciMLOperator` and `jac` is omitted, the constructor
creates a Jacobian update using `update_coefficients!` for the in-place form and
`update_coefficients` for the out-of-place form.
Refer to the AbstractSciMLOperators documentation for more information
on setting up time/parameter dependent operators.

## Examples

### Declaring Explicit Jacobians for ODEs

The most standard case, declaring a function for a Jacobian is done by overloading
the function `f(du,u,p,t)` with an in-place updating function for the Jacobian:
`f_jac(J,u,p,t)` where the value type is used for dispatch. For example,
take the Lotka-Volterra model:

```julia
function f(du, u, p, t)
    du[1] = 2.0 * u[1] - 1.2 * u[1] * u[2]
    du[2] = -3 * u[2] + u[1] * u[2]
    return
end
```

To declare the Jacobian, we simply add the dispatch:

```julia
function f_jac(J,u,p,t)
    J[1,1] = 2.0 - 1.2 * u[2]
    J[1,2] = -1.2 * u[1]
    J[2,1] = 1 * u[2]
    J[2,2] = -3 + u[1]
    return
end
```

Then we can supply the Jacobian with our ODE as:

```julia
ff = ODEFunction(f; jac = f_jac)
```

and use this in an `ODEProblem`:

```julia
prob = ODEProblem(ff, ones(2), (0.0, 10.0))
```

## Symbolically Generating the Functions

See the `modelingtoolkitize` function from
[ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/) for
automatically symbolically generating the Jacobian and more from the
numerically-defined functions.
"""
struct ODEFunction{
        iip, specialize, F, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt, WP, TPJ,
        VJP_P,
        O, TCV,
        SYS, ID <: Union{Nothing, OverrideInitData}, NLP <: Union{Nothing, ODENLStepData},
    } <:
    AbstractODEFunction{iip}
    f::F
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    W_prototype::WP
    paramjac::TPJ
    vjp_p::VJP_P
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
    nlstep_data::NLP
end

"""
$(TYPEDEF)

A representation of a split ODE function `f`, defined by:

```math
M \\frac{du}{dt} = f_1(u,p,t) + f_2(u,p,t)
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

Generally, for ODE integrators the `f_1` portion should be considered the
"stiff portion of the model" with larger timescale separation, while the
`f_2` portion should be considered the "non-stiff portion". This interpretation
is directly used in integrators like IMEX (implicit-explicit integrators)
and exponential integrators.

## Constructor

```julia
SplitFunction{iip, specialize}(
    f1, f2;
    mass_matrix = __has_mass_matrix(f1) ? f1.mass_matrix : I,
    analytic = __has_analytic(f1) ? f1.analytic : nothing,
    tgrad= __has_tgrad(f1) ? f1.tgrad : nothing,
    jac = __has_jac(f1) ? f1.jac : nothing,
    jvp = __has_jvp(f1) ? f1.jvp : nothing,
    vjp = __has_vjp(f1) ? f1.vjp : nothing,
    jac_prototype = __has_jac_prototype(f1) ? f1.jac_prototype : nothing,
    W_prototype = __has_W_prototype(f1) ? f1.W_prototype : nothing,
    sparsity = __has_sparsity(f1) ? f1.sparsity : jac_prototype,
    paramjac = __has_paramjac(f1) ? f1.paramjac : nothing,
    colorvec = __has_colorvec(f1) ? f1.colorvec : nothing,
    sys = __has_sys(f1) ? f1.sys : nothing
)
```

Note that only the functions `f_i` themselves are required. These functions should
be given as `f_i!(du,u,p,t)` or `du = f_i(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of the `SplitFunction`. These include:

- `mass_matrix`: the mass matrix `M` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f_1(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df_1}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df_1}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df_1}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `W_prototype`: a prototype matrix matching the type that matches the W matrix. For example,
  if the Jacobian is tridiagonal, and the mass_matrix is diagonal, then an appropriately sized `Tridiagonal`
  matrix can be used as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the W matrix.
  The default is `nothing`, which means a W of appropriate type for the jacobian and linear solver
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df_1}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## Note on the Derivative Definition

The derivatives, such as the Jacobian, are only defined on the `f1` portion of the split ODE.
This is used to treat the `f1` implicit while keeping the `f2` portion explicit.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the SplitFunction type directly match the names of the inputs.

## Symbolically Generating the Functions

See the `modelingtoolkitize` function from
[ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/) for
automatically symbolically generating the Jacobian and more from the
numerically-defined functions. See `ModelingToolkit.SplitODEProblem` for
information on generating the SplitFunction from this symbolic engine.
"""
struct SplitFunction{
        iip, specialize, F1, F2, TMM, C, Ta, Tt, TJ, JVP, VJP, JP, WP, SP, TW, TWt,
        TPJ, O, TCV, SYS, ID <: Union{Nothing, OverrideInitData},
        NLP <: Union{Nothing, ODENLStepData},
    } <: AbstractODEFunction{iip}
    f1::F1
    f2::F2
    mass_matrix::TMM
    _func_cache::C
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    W_prototype::WP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
    nlstep_data::NLP
end

"""
$(TYPEDEF)

A representation of an ODE function `f`, defined by:

```math
M \\frac{du}{dt} = f(u,p,t)
```

as a partitioned ODE:

```math
\\begin{align*}
M_1 \\frac{du}{dt} = f_1(u,p,t) \\\\
M_2 \\frac{du}{dt} = f_2(u,p,t)
\\end{align*}
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DynamicalODEFunction{iip, specialize}(
    f1, f2;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the functions `f_i` themselves are required. These functions should
be given as `f_i!(du,u,p,t)` or `du = f_i(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M_i` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator. Should be given as a tuple
  of mass matrices, i.e. `(M_1, M_2)` for the mass matrices of equations 1 and 2
  respectively.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DynamicalODEFunction type directly match the names of the inputs.
"""
struct DynamicalODEFunction{
        iip, specialize, F1, F2, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW,
        TWt, TPJ,
        O, TCV, SYS, ID,
    } <: AbstractODEFunction{iip}
    f1::F1
    f2::F2
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for delay differential equation function containers.

Subtypes represent right-hand sides that depend on the current state and a
history object, using `f(du, u, h, p, t)` for in-place functions or
`f(u, h, p, t)` for out-of-place functions. The history object is supplied by
the DDE/SDDE integrator and should be queried using the delay-problem history
interface. Optional derivative, sparsity, mass-matrix, symbolic, and
initialization fields follow the same conventions as [`AbstractODEFunction`](@ref),
with callback signatures extended by the `h` argument.
"""
abstract type AbstractDDEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a DDE function `f`, defined by:

```math
M \\frac{du}{dt} = f(u,h,p,t)
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DDEFunction{iip, specialize}(
    f;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,h,p,t)` or `du = f(u,h,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling. The history function
`h` acts as an interpolator over time, i.e. `h(t)` with options matching
the solution interface, i.e. `h(t; save_idxs = 2)`.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,h,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,h,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,h,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,h,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,h,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DDEFunction type directly match the names of the inputs.
"""
struct DDEFunction{
        iip, specialize, F, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt, TPJ, O, TCV, SYS, ID,
    } <:
    AbstractDDEFunction{iip}
    f::F
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of a DDE function `f`, defined by:

```math
M \\frac{du}{dt} = f(u,h,p,t)
```

as a partitioned ODE:

```math
\\begin{align*}
M_1 \\frac{du}{dt} = f_1(u,h,p,t) \\\\
M_2 \\frac{du}{dt} = f_2(u,h,p,t)
\\end{align*}
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DynamicalDDEFunction{iip, specialize}(
    f1, f2;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the functions `f_i` themselves are required. These functions should
be given as `f_i!(du,u,h,p,t)` or `du = f_i(u,h,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling. The history function
`h` acts as an interpolator over time, i.e. `h(t)` with options matching
the solution interface, i.e. `h(t; save_idxs = 2)`.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M_i` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator. Should be given as a tuple
  of mass matrices, i.e. `(M_1, M_2)` for the mass matrices of equations 1 and 2
  respectively.
- `analytic(u0,h,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,h,p,t)` or `dT=tgrad(u,h,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,h,p,t)` or `J=jac(u,h,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,h,p,t)` or `Jv=jvp(v,u,h,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,h,p,t)` or `Jv=vjp(v,u,h,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,h,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DynamicalDDEFunction type directly match the names of the inputs.
"""
struct DynamicalDDEFunction{
        iip, specialize, F1, F2, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW,
        TWt, TPJ,
        O, TCV, SYS, ID,
    } <: AbstractDDEFunction{iip}
    f1::F1
    f2::F2
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for discrete dynamical-system function containers.

Explicit discrete functions update a state sequence through signatures such as
`f(du, u, p, t)` or `f(u, p, t)`. Implicit discrete functions represent
residual equations for the next state, commonly `f(resid, u_next, u, p, t)` or
`f(u_next, u, p, t)`. Concrete subtypes should document which map or residual
signature they implement, whether an analytic solution callback is available,
and any residual prototype needed by solvers.
"""
abstract type AbstractDiscreteFunction{iip} <:
AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a discrete dynamical system `f`, defined by:

```math
u_{n+1} = f(u,p,t_{n+1})
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DiscreteFunction{iip, specialize}(
    f;
    analytic = __has_analytic(f) ? f.analytic : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,p,t)` or `du = f(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DiscreteFunction type directly match the names of the inputs.
"""
struct DiscreteFunction{iip, specialize, F, Ta, O, SYS, ID} <:
    AbstractDiscreteFunction{iip}
    f::F
    analytic::Ta
    observed::O
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of an discrete dynamical system `f`, defined by:

```math
0 = f(u_{n+1}, u_n, p, t_{n+1}, \\text{integ})
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.
`integ` contains the fields:
```julia
dt: the time step
```

## Constructor

```julia
ImplicitDiscreteFunction{iip, specialize}(
    f;
    analytic = __has_analytic(f) ? f.analytic : nothing,
    resid_prototype = __has_resid_prototype(f) ? f.resid_prototype : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(residual, u_next, u, p, t)` or `residual = f(u_next, u, p, t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the ImplicitDiscreteFunction type directly match the names of the inputs.
"""
struct ImplicitDiscreteFunction{iip, specialize, F, Ta, O, SYS, RP, ID} <:
    AbstractDiscreteFunction{iip}
    f::F
    analytic::Ta
    observed::O
    sys::SYS
    resid_prototype::RP
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for stochastic differential equation function containers.

Subtypes represent drift/diffusion systems such as
`du = f(u, p, t) dt + g(u, p, t) dW`. The drift and diffusion callbacks must
use a consistent in-place convention: `f(du, u, p, t)` and `g(du, u, p, t)` for
in-place functions, or `f(u, p, t)` and `g(u, p, t)` for out-of-place functions.
Optional Jacobian-like callbacks describe the drift unless the concrete subtype
documents otherwise; Milstein-style diffusion derivatives are carried by
`ggprime` when supported.
"""
abstract type AbstractSDEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of an SDE function `f`, defined by:

```math
M \\, du = f(u,p,t) \\, dt + g(u,p,t) \\, dW
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
SDEFunction{iip, specialize}(
    f, g;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    ggprime = nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that both the function `f` and `g` are required. This function should
be given as `f!(du,u,p,t)` or `du = f(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `ggprime(J,u,p,t)` or `J = ggprime(u,p,t)`: returns the Milstein derivative
  ``\\frac{dg(u,p,t)}{du} g(u,p,t)``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the ODEFunction type directly match the names of the inputs.
"""
struct SDEFunction{
        iip, specialize, F, G, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt, TPJ,
        GG, O,
        TCV, SYS, ID,
    } <: AbstractSDEFunction{iip}
    f::F
    g::G
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    ggprime::GG
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of a split SDE function `f`, defined by:

```math
M \\, du = f_1(u,p,t) \\, dt + f_2(u,p,t) \\, dt + g(u,p,t) \\, dW
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

Generally, for SDE integrators the `f_1` portion should be considered the
"stiff portion of the model" with larger timescale separation, while the
`f_2` portion should be considered the "non-stiff portion". This interpretation
is directly used in integrators like IMEX (implicit-explicit integrators)
and exponential integrators.

## Constructor

```julia
SplitSDEFunction{iip, specialize}(
    f1, f2, g;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    ggprime = nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the function `f` itself is required. All of the remaining functions
are optional for improving or accelerating the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the SDE function. Can be used
  to determine that the equation is actually a stochastic differential-algebraic equation (SDAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/sdae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f_1(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df_1}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative``\\frac{df_1}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative``\\frac{df_1}{du}^∗ v``
- `ggprime(J,u,p,t)` or `J = ggprime(u,p,t)`: returns the Milstein derivative
  ``\\frac{dg(u,p,t)}{du} g(u,p,t)``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df_1}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## Note on the Derivative Definition

The derivatives, such as the Jacobian, are only defined on the `f1` portion of the split ODE.
This is used to treat the `f1` implicit while keeping the `f2` portion explicit.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the SplitSDEFunction type directly match the names of the inputs.
"""
struct SplitSDEFunction{
        iip, specialize, F1, F2, G, TMM, C, Ta, Tt, TJ, JVP, VJP, JP, SP,
        TW,
        TWt, TPJ,
        O, TCV, SYS, ID,
    } <: AbstractSDEFunction{iip}
    f1::F1
    f2::F2
    g::G
    mass_matrix::TMM
    _func_cache::C
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of an SDE function `f` and `g`, defined by:

```math
M \\, du = f(u,p,t) \\, dt + g(u,p,t) \\, dW_t
```

as a partitioned ODE:

```math
\\begin{align*}
M_1 \\, du &= f_1(u,p,t) \\, dt + g(u,p,t) \\, dW_t \\\\
M_2 \\, du &= f_2(u,p,t) \\, dt + g(u,p,t) \\, dW_t
\\end{align*}
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DynamicalSDEFunction{iip, specialize}(
    f1, f2;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    ggprime = nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the functions `f_i` themselves are required. These functions should
be given as `f_i!(du,u,p,t)` or `du = f_i(u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M_i` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator. Should be given as a tuple
  of mass matrices, i.e. `(M_1, M_2)` for the mass matrices of equations 1 and 2
  respectively.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `ggprime(J,u,p,t)` or `J = ggprime(u,p,t)`: returns the Milstein derivative
  ``\\frac{dg(u,p,t)}{du} g(u,p,t)``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DynamicalSDEFunction type directly match the names of the inputs.
"""
struct DynamicalSDEFunction{
        iip, specialize, F1, F2, G, TMM, C, Ta, Tt, TJ, JVP, VJP, JP,
        SP,
        TW, TWt,
        TPJ, O, TCV, SYS, ID,
    } <: AbstractSDEFunction{iip}
    # This is a direct copy of the SplitSDEFunction, maybe it's not necessary and the above can be used instead.
    f1::F1
    f2::F2
    g::G
    mass_matrix::TMM
    _func_cache::C
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for random ordinary differential equation function containers.

RODE functions use a solver-supplied noise/history value `W` in addition to the
ODE arguments, with signatures `f(du, u, p, t, W)` or `f(u, p, t, W)`.
Concrete subtypes should document whether analytic callbacks are pointwise in
`W` or operate on the full solution/noise history, and which derivative
callbacks are supported for the random input convention.
"""
abstract type AbstractRODEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a RODE function `f`, defined by:

```math
M \\frac{du}{dt} = f(u,p,t,W)
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
RODEFunction{iip, specialize}(
    f;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing,
    analytic_full = __has_analytic_full(f) ? f.analytic_full : false
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,p,t,W)` or `du = f(u,p,t,W)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the RODE function. Can be used
  to determine that the equation is actually a random differential-algebraic equation (RDAE)
  if `M` is singular.
- `analytic`: `(u0,p,t,W)` or `analytic(sol)`: used to pass an analytical solution function for the analytical
  solution of the RODE. Generally only used for testing and development of the solvers.
  The exact form depends on the field `analytic_full`.
- `analytic_full`: a boolean to indicate whether to use the form `analytic(u0,p,t,W)` (if `false`)
  or the form `analytic!(sol)` (if `true`). The former is expected to return the solution `u(t)` of
  the equation, given the initial condition `u0`, the parameter `p`, the current time `t` and the
  value `W=W(t)` of the noise at the given time `t`. The latter case is useful when the solution
  of the RODE depends on the whole history of the noise, which is available in `sol.W.W`, at
  times `sol.W.t`. In this case, `analytic(sol)` must mutate explicitly the field `sol.u_analytic`
  with the corresponding expected solution at `sol.W.t` or `sol.t`.
- `tgrad(dT,u,p,t,W)` or `dT=tgrad(u,p,t,W)`: returns ``\\frac{∂f(u,p,t,W)}{∂t}``
- `jac(J,u,p,t,W)` or `J=jac(u,p,t,W)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t,W)` or `Jv=jvp(v,u,p,t,W)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t,W)` or `Jv=vjp(v,u,p,t,W)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t,W)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the RODEFunction type directly match the names of the inputs.
"""
struct RODEFunction{
        iip, specialize, F, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt, TPJ, O, TCV, SYS,
        ID,
    } <:
    AbstractRODEFunction{iip}
    f::F
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    analytic_full::Bool
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for fully implicit differential-algebraic equation function
containers.

DAE functions represent residuals `G(du, u, p, t) = 0`, using
`f(resid, du, u, p, t)` for in-place functions or `f(du, u, p, t)` for
out-of-place functions. Jacobian callbacks may provide the combined solver
Jacobian `gamma * dG/d(du) + dG/du`, or separate `jac_du` and `jac_u`
components when supported. Optional derivative, sparsity, symbolic, and
initialization metadata follow the [`AbstractSciMLFunction`](@ref) trait
contract.
"""
abstract type AbstractDAEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of an implicit DAE function `f`, defined by:

```math
0 = f{\\left(\\frac{du}{dt},u,p,t\\right)}
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DAEFunction{iip, specialize}(
    f;
    analytic = __has_analytic(f) ? f.analytic : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jac_u = __has_jac_u(f) ? f.jac_u : nothing,
    jac_du = __has_jac_du(f) ? f.jac_du : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing,
    nlstep_data = __has_nlstep_data(f) ? f.nlstep_data : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(out,du,u,p,t)` or `out = f(du,u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `jac(J,du,u,p,gamma,t)` or `J=jac(du,u,p,gamma,t)`: returns the implicit DAE Jacobian
  defined as ``γ \\frac{dG}{d(du)} + \\frac{dG}{du}``
- `jac_u(J,du,u,p,t)` or `J=jac_u(du,u,p,t)`: returns the partial DAE Jacobian
  ``\\frac{dG}{du}``
- `jac_du(J,du,u,p,t)` or `J=jac_du(du,u,p,t)`: returns the partial DAE Jacobian
  ``\\frac{dG}{d(du)}``
  When `jac_u` and `jac_du` are provided, the solver can efficiently reuse them when only
  the coupling coefficient γ changes (e.g., step size or order changes), avoiding full Jacobian
  recomputation. If only `jac` is provided, the solver extracts the components automatically.
- `jvp(Jv,v,du,u,p,gamma,t)` or `Jv=jvp(v,du,u,p,gamma,t)`: returns the directional
  derivative``\\frac{df}{du} v``
- `vjp(Jv,v,du,u,p,gamma,t)` or `Jv=vjp(v,du,u,p,gamma,t)`: returns the adjoint
  derivative``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.
- `nlstep_data`: an [`ODENLStepData`](@ref SciMLBase.ODENLStepData) holding a structured
  nonlinear problem for the implicit stage solve, or `nothing`. Implicit DAE integrators
  which support it solve this problem in place of building a stage-equation closure. See the
  `ODENLStepData` documentation for the stage equation the nonlinear problem must represent
  in the fully implicit case.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DAEFunction type directly match the names of the inputs.

## Examples


### Declaring Explicit Jacobians for DAEs

For fully implicit ODEs (`DAEProblem`s), a slightly different Jacobian function
is necessary. For the DAE

```math
G(du,u,p,t) = \\text{res}
```

The Jacobian should be given in the form `gamma*dG/d(du) + dG/du ` where `gamma`
is given by the solver. This means that the signature is:

```julia
f(J, du, u, p, gamma, t)
```

For example, for the equation

```julia
function testjac(res, du, u, p, t)
    res[1] = du[1] - 2.0 * u[1] + 1.2 * u[1] * u[2]
    res[2] = du[2] - 3 * u[2] - u[1] * u[2]
    return
end
```

we would define the Jacobian as:

```julia
function testjac(J, du, u, p, gamma, t)
    J[1, 1] = gamma - 2.0 + 1.2 * u[2]
    J[1, 2] = 1.2 * u[1]
    J[2, 1] = - 1 * u[2]
    J[2, 2] = gamma - 3 - u[1]
    return
end
```

## Symbolically Generating the Functions

See the `modelingtoolkitize` function from
[ModelingToolkit.jl](https://docs.sciml.ai/ModelingToolkit/stable/) for
automatically symbolically generating the Jacobian and more from the
numerically-defined functions.
"""
struct DAEFunction{
        iip, specialize, F, Ta, Tt, TJ, TJU, TJD, JVP, VJP, JP, SP, TW, TWt, TPJ, O,
        TCV,
        SYS, ID, NLP <: Union{Nothing, ODENLStepData},
    } <:
    AbstractDAEFunction{iip}
    f::F
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jac_u::TJU
    jac_du::TJD
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
    nlstep_data::NLP
end

"""
$(TYPEDEF)

Interface for stochastic delay differential equation function containers.

SDDE functions combine the SDE drift/diffusion convention with a delay history
argument, using `f(du, u, h, p, t)` and `g(du, u, h, p, t)` for in-place
functions or `f(u, h, p, t)` and `g(u, h, p, t)` for out-of-place functions.
Concrete subtypes should document their history queries, noise-rate shape, and
which optional derivative callbacks are defined for the delayed drift.
"""
abstract type AbstractSDDEFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a SDDE function `f`, defined by:

```math
M \\, du = f(u,h,p,t) \\, dt + g(u,h,p,t) \\, dW_t
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
SDDEFunction{iip, specialize}(
    f, g;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,h,p,t)` or `du = f(u,h,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling. The history function
`h` acts as an interpolator over time, i.e. `h(t)` with options matching
the solution interface, i.e. `h(t; save_idxs = 2)`.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `mass_matrix`: the mass matrix `M` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,h,p,t)` or `dT=tgrad(u,p,t)`: returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,u,h,p,t)` or `J=jac(u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,h,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,h,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,h,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DDEFunction type directly match the names of the inputs.
"""
struct SDDEFunction{
        iip, specialize, F, G, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt, TPJ,
        GG, O,
        TCV, SYS, ID,
    } <: AbstractSDDEFunction{iip}
    f::F
    g::G
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    ggprime::GG
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for nonlinear system function containers.

Subtypes represent systems `f(u, p) = 0`, using `f(resid, u, p)` for in-place
functions or `f(u, p)` for out-of-place functions. Optional callbacks include
analytic solutions, Jacobians, Jacobian-vector and vector-Jacobian products,
parameter Jacobians, mass-matrix-like metadata, residual prototypes, sparsity
and coloring data, symbolic systems, observed quantities, and initialization
data.
"""
abstract type AbstractNonlinearFunction{iip} <: AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

A representation of a nonlinear system of equations `f`, defined by:

```math
0 = f(u,p)
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
NonlinearFunction{iip, specialize}(
    f;
    analytic = __has_analytic(f) ? f.analytic : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(du,u,p)` or `du = f(u,p)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `analytic(u0,p)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `jac(J,u,p)` or `J=jac(u,p)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p)` or `Jv=jvp(v,u,p)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p)` or `Jv=vjp(v,u,p)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
  It may also be an `AbstractSciMLOperator`, in which case `jac(u,p)` may return an operator that
  NonlinearSolve.jl passes to the linear solver as is: `mul!` for Krylov methods, and
  `convert(AbstractMatrix, op)` for factorizations (so it must be convertible for those).
- `paramjac(pJ,u,p)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## lambda_extended: λ-Extended Argument Convention for `HomotopyProblem`

When the function is destined for a [`HomotopyProblem`](@ref), every function follows
the λ-extended argument convention with the scalar continuation parameter λ as a
trailing argument: the residual is `f(u, p, λ)` / `f!(du, u, p, λ)` and the derivative
functions gain the same trailing argument, e.g. `jac(u, p, λ)` / `jac(J, u, p, λ)`.
Passing the keyword argument `lambda_extended = true` to the constructor validates
`jac`, `jvp`, and `vjp` against these λ-extended arities instead of the standard
nonlinear ones, so a bare λ-extended Jacobian is accepted. `lambda_extended` only
affects constructor-time argument checking; it is not stored as a field.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the NonlinearFunction type directly match the names of the inputs.
"""
struct NonlinearFunction{
        iip, specialize, F, TMM, Ta, Tt, TJ, JVP, VJP, JP, SP, TW, TWt,
        TPJ, O, TCV, SYS, RP, ID,
    } <: AbstractNonlinearFunction{iip}
    f::F
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    resid_prototype::RP
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of a polynomial nonlinear system of equations given by

```math
0 = f(\\text{polynomialize}(u, p), p)
```

Designed to be used for solving with HomotopyContinuation.

## Constructor

$(TYPEDSIGNATURES)

Note that only the function `f` is required. This function should be given as `f!(du,u,p)`
or `du = f(u,p)`. See the section on `iip` for more details on in-place vs out-of-place
handling.

To provide the Jacobian function etc, `f` must be a [`NonlinearFunction`](@ref) with the
required fields populated.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the `HomotopyNonlinearFunction` type directly match the names of the inputs.

$(FIELDS)
"""
struct HomotopyNonlinearFunction{iip, specialize, F, P, Q, D} <:
    SciMLBase.AbstractNonlinearFunction{iip}
    """
    The polynomial function `f`. Stored as a `NonlinearFunction{iip, specialize}`. If not
    provided to the constructor as a `NonlinearFunction`, it will be appropriately wrapped.
    """
    f::F
    """
    The nonlinear system may be a polynomial of non-polynomial functions. For example,
    ```math
    \\begin{align*}
        \\sin^2(x^2) + 2\\sin(x^2) + 1 &= 0 \\\\
        \\log(x + y) ^ 3 &= 0.5
    \\end{align*}
    ```

    is a polynomial in `[sin(x^2), log(x + y)]`. To allow for such systems, `polynomialize`
    converts the state vector of the original system (termed as an "original space" vector)
    to the state vector of the polynomial system (termed as a "polynomial space" vector).
    In the above example, it will be the function:

    ```julia
    function polynomialize(u, p)
        x, y = u
        return [sin(x^2), log(x + y)]
    end
    ```

    We refer to `[x, y]` as being in "original space" and `[sin(x^2), log(x + y)]` as being
    in "polynomial space".

    This defaults to a function which returns `u` as-is.
    """
    polynomialize::P
    """
    The inverse operation of `polynomialize`.

    This function takes as input a vector `u′` in "polynomial space" and returns a collection of
    vectors `uᵢ ∀ i ∈ {1..n}` in "original space" such that `polynomialize(uᵢ, p) == u′ ∀ i`.
    A collection is returned since the mapping may not be bijective. For periodic functions
    which have infinite such vectors `uᵢ`, it is up to the user to choose which ones to return.

    In the aforementioned example in `polynomialize`, this function will be:

    ```julia
    function unpolynomialize(u, p)
        a, b = u
        return [
            [sqrt(asin(a)), exp(b) - sqrt(asin(a))],
            [-sqrt(asin(a)), exp(b) + sqrt(asin(a))],
        ]
    end
    ```

    There are of course an infinite number of such functions due to the presence of `sin`.
    This example chooses to return the roots in the interval `[-π/2, π/2]`.
    """
    unpolynomialize::Q
    """
    A function of the form `denominator(u, p) -> denoms` where `denoms` is an array of
    denominator terms which cannot be zero. This is useful when `f` represents the
    numerator of a rational function. Roots of `f` which cause any of the values in
    `denoms` to be below a threshold will be excluded. Note that here `u` must be in
    "polynomial space".
    """
    denominator::D
end

"""
$(TYPEDEF)

Interface for one-dimensional interval nonlinear function containers.

Subtypes represent scalar or residual-valued equations over an interval
variable, using `f(out, t, p)` for in-place functions or `f(t, p)` for
out-of-place functions. Concrete wrappers should document their analytic
callback and symbolic metadata conventions.
"""
abstract type AbstractIntervalNonlinearFunction{iip} <: AbstractSciMLFunction{iip} end

"""
$(TYPEDEF)

A representation of an interval nonlinear system of equations `f`, defined by:

```math
f(t,p) = u = 0
```

and all of its related functions. For all cases, `p` are the parameters and `t` is the
interval variable.

## Constructor

```julia
IntervalNonlinearFunction{iip, specialize}(
    f;
    analytic = __has_analytic(f) ? f.analytic : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

Note that only the function `f` itself is required. This function should
be given as `f!(u,t,p)` or `u = f(t,p)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `analytic(p)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `jac(J,t,p)` or `J=jac(t,p)`: returns ``\\frac{df}{dt}``, for the solvers that use
  the derivative of `f`.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the IntervalNonlinearFunction type directly match the names of the inputs.
"""
struct IntervalNonlinearFunction{
        iip, specialize, F, Ta, TJ,
        O, SYS, ID,
    } <: AbstractIntervalNonlinearFunction{iip}
    f::F
    analytic::Ta
    jac::TJ
    observed::O
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of an objective function `f`, defined by:

```math
\\min_u f(u,p)
```

and all of its related functions, such as the gradient of `f`, its Hessian,
and more. For all cases, `u` is the state which in this case are the
optimization variables and `p` are the fixed parameters or data.

## Constructor

```julia
OptimizationFunction{iip, specialize}(
    f, adtype::AbstractADType = NoAD();
    grad = nothing, hess = nothing, hv = nothing,
    cons = nothing, cons_j = nothing, cons_jvp = nothing,
    cons_vjp = nothing, cons_h = nothing,
    hess_prototype = nothing,
    cons_jac_prototype = nothing,
    cons_hess_prototype = nothing,
    observed = __has_observed(f) ? f.observed : DEFAULT_OBSERVED_NO_TIME,
    lag_h = nothing,
    hess_colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    cons_jac_colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    cons_hess_colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    lag_hess_colorvec = nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

## Positional Arguments

  - `f(u,p)`: the function to optimize. `u` are the optimization variables and
    `p` are fixed parameters or data used in the objective,
    even if no such parameters are used in the objective it should be an
    argument in the function. For minibatching `p` can be used to pass in
    a minibatch, take a look at the tutorial [here](https://docs.sciml.ai/Optimization/stable/tutorials/minibatch/)
    to see how to do it.
    This should return a scalar, the loss value, as the return output.
  - `adtype`: see the Defining Optimization Functions via AD section below.

## Keyword Arguments

  - `grad(G,u,p)` or `G=grad(u,p)`: the gradient of `f` with respect to `u`.
  - `hess(H,u,p)` or `H=hess(u,p)`: the Hessian of `f` with respect to `u`.
  - `hv(Hv,u,v,p)` or `Hv=hv(u,v,p)`: the Hessian-vector product ``(d^2 f / du^2) v``.
  - `cons(res,u,p)` or `res=cons(u,p)` : the constraints function, should mutate the passed `res` array
    with value of the `i`th constraint, evaluated at the current values of variables
    inside the optimization routine. This takes just the function evaluations
    and the equality or inequality assertion is applied by the solver based on the constraint
    bounds passed as `lcons` and `ucons` to [`OptimizationProblem`](@ref), in case of equality
    constraints `lcons` and `ucons` should be passed equal values.
  - `cons_j(J,u,p)` or `J=cons_j(u,p)`: the Jacobian of the constraints.
  - `cons_jvp(Jv,u,v,p)` or `Jv=cons_jvp(u,v,p)`: the Jacobian-vector product of the constraints.
  - `cons_vjp(Jv,u,v,p)` or `Jv=cons_vjp(u,v,p)`: the Jacobian-vector product of the constraints.
  - `cons_h(H,u,p)` or `H=cons_h(u,p)`: the Hessian of the constraints, provided as
    an array of Hessians with `res[i]` being the Hessian with respect to the `i`th output on `cons`.
  - `hess_prototype`: a prototype matrix matching the type that matches the Hessian. For example,
    if the Hessian is tridiagonal, then an appropriately sized `Hessian` matrix can be used
    as the prototype and optimization solvers will specialize on this structure where possible. Non-structured
    sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Hessian.
    The default is `nothing`, which means a dense Hessian.
  - `cons_jac_prototype`: a prototype matrix matching the type that matches the constraint Jacobian.
    The default is `nothing`, which means a dense constraint Jacobian.
  - `cons_hess_prototype`: a prototype matrix matching the type that matches the constraint Hessian.
    This is defined as an array of matrices, where `hess[i]` is the Hessian w.r.t. the `i`th output.
    For example, if the Hessian is sparse, then `hess` is a `Vector{SparseMatrixCSC}`.
    The default is `nothing`, which means a dense constraint Hessian.
  - `lag_h(res,u,sigma,mu,p)` or `res=lag_h(u,sigma,mu,p)`: the Hessian of the Lagrangian,
    where `sigma` is a multiplier of the cost function and `mu` are the Lagrange multipliers
    multiplying the constraints. This can be provided instead of `hess` and `cons_h`
    to solvers that directly use the Hessian of the Lagrangian.
  - `hess_colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
    pattern of the `hess_prototype`. This specializes the Hessian construction when using
    finite differences and automatic differentiation to be computed in an accelerated manner
    based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
    internally computed on demand when required. The cost of this operation is highly dependent
    on the sparsity pattern.
  - `cons_jac_colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
    pattern of the `cons_jac_prototype`.
  - `cons_hess_colorvec`: an array of color vector according to the SparseDiffTools.jl definition for
    the sparsity pattern of the `cons_hess_prototype`.

When [Symbolic Problem Building with ModelingToolkit](https://docs.sciml.ai/Optimization/stable/tutorials/symbolic/)
interface is used the following arguments are also relevant:

  - `observed`: an algebraic combination of optimization variables that is of interest to the user
    which will be available in the solution. This can be single or multiple expressions.
  - `sys`: field that stores the `OptimizationSystem`.

## Defining Optimization Functions via AD

While using the keyword arguments gives the user control over defining
all of the possible functions, the simplest way to handle the generation
of an `OptimizationFunction` is by specifying an option from ADTypes.jl
which lets the user choose the Automatic Differentiation backend to use
for automatically filling in all of the extra functions. For example,

```julia
OptimizationFunction(f, AutoForwardDiff())
```

will use [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) to define
all of the necessary functions. Note that if any functions are defined
directly, the auto-AD definition does not overwrite the user's choice.

Each AD-based constructor is documented by the package that implements the
corresponding [ADTypes.jl](https://github.com/SciML/ADTypes.jl) backend.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

```julia
OptimizationFunction{iip, specialize}(f, adtype = NoAD(); kwargs...)
```

The default is [`FullSpecialize`](@ref): the solvers compile for the concrete types of
the functions and of `p`. With [`AutoSpecialize`](@ref), supporting solver paths hide
the types of the functions behind wrappers when the problem is solved, so the solver
code compiles once for all objectives. [`AutoDespecialize`](@ref) additionally stores
`p` in a [`DespecializedParameters`](@ref) container. The functions themselves stay
fully specialized behind the wrappers; each call pays one dynamic dispatch. Support is
solver-specific, and paths without it (for example out-of-place functions) fall back to
`FullSpecialize`. [`specialization`](@ref) returns the marker; it is stored as the last
type parameter, after the field types.

## Fields

The fields of the OptimizationFunction type directly match the names of the inputs.
"""
struct OptimizationFunction{
        iip, AD, F, G, FG, H, FGH, HV, C, CJ, CJV, CVJ, CH, HP, CJP, CHP, O,
        EX, CEX, SYS, LH, LHP, HCV, CJCV, CHCV, LHCV, ID, S,
    } <:
    AbstractOptimizationFunction{iip}
    f::F
    adtype::AD
    grad::G
    fg::FG
    hess::H
    fgh::FGH
    hv::HV
    cons::C
    cons_j::CJ
    cons_jvp::CJV
    cons_vjp::CVJ
    cons_h::CH
    hess_prototype::HP
    cons_jac_prototype::CJP
    cons_hess_prototype::CHP
    observed::O
    expr::EX
    cons_expr::CEX
    sys::SYS
    lag_h::LH
    lag_hess_prototype::LHP
    hess_colorvec::HCV
    cons_jac_colorvec::CJCV
    cons_hess_colorvec::CHCV
    lag_hess_colorvec::LHCV
    initialization_data::ID
end

"""
$(TYPEDEF)

Representation of a vector-valued objective for multi-objective optimization.

`MultiObjectiveOptimizationFunction` is the multi-output analogue of
`OptimizationFunction`. The objective `f(u, p)` returns one value per objective,
and optional derivative callbacks describe derivatives of that vector-valued
objective and any constraints. The `jac` field replaces the scalar-objective
`grad` field, while the constraint, Hessian, Hessian-vector product, sparsity,
color-vector, symbolic, and initialization fields follow the same conventions as
`OptimizationFunction`.

Constructors accept an ADTypes `adtype`, defaulting to `NoAD()`, plus optional
manually supplied derivative callbacks and prototypes. Solver packages should
query which fields are present rather than assuming every derivative is
available.

# Fields

$(TYPEDFIELDS)
"""
struct MultiObjectiveOptimizationFunction{
        iip, AD, F, J, H, HV, C, CJ, CJV, CVJ, CH, HP, CJP, CHP, O,
        EX, CEX, SYS, LH, LHP, HCV, CJCV, CHCV, LHCV, ID,
    } <:
    AbstractOptimizationFunction{iip}
    f::F
    adtype::AD
    jac::J
    hess::H
    hv::HV
    cons::C
    cons_j::CJ
    cons_jvp::CJV
    cons_vjp::CVJ
    cons_h::CH
    hess_prototype::HP
    cons_jac_prototype::CJP
    cons_hess_prototype::CHP
    observed::O
    expr::EX
    cons_expr::CEX
    sys::SYS
    lag_h::LH
    lag_hess_prototype::LHP
    hess_colorvec::HCV
    cons_jac_colorvec::CJCV
    cons_hess_colorvec::CHCV
    lag_hess_colorvec::LHCV
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for ODE right-hand sides with an explicit input/control argument.

Concrete subtypes represent systems such as `dx/dt = f(x, u, p, t)`, where `x`
is the state and `u` is an external input or control. In-place functions use
`f(dx, x, u, p, t)` and out-of-place functions use `f(x, u, p, t)`. Optional
`jac` callbacks differentiate with respect to `x`, while `controljac`
callbacks differentiate with respect to the input/control argument. Other
derivative, prototype, sparsity, symbolic, and initialization fields follow the
ODE-function conventions.
"""
abstract type AbstractODEInputFunction{iip} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a ODE function `f` with inputs, defined by:

```math
\\frac{dx}{dt} = f(x, u, p, t)
```
where `x` are the states of the system and `u` are the inputs (which may represent
different things in different contexts, such as control variables in optimal control).

Includes all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

```julia
ODEInputFunction{iip, specialize}(
    f;
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    control_jac = __has_controljac(f) ? f.controljac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    controljac_prototype = __has_controljac_prototype(f) ? f.controljac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
)
```

`f` should be given as `f(x_out,x,u,p,t)` or `out = f(x,u,p,t)`.
See the section on `iip` for more details on in-place vs out-of-place handling.

- `mass_matrix`: the mass matrix `M` represented in the BVP function. Can be used
  to determine that the equation is actually a BVP for differential algebraic equation (DAE)
  if `M` is singular.
- `jac(J,dx,x,u,p,gamma,t)` or `J=jac(dx,x,u,p,gamma,t)`: returns ``\\frac{df}{dx}``
- `control_jac(J,du,x,u,p,gamma,t)` or `J=control_jac(du,x,u,p,gamma,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,du,x,u,p,gamma,t)` or `Jv=jvp(v,du,x,u,p,gamma,t)`: returns the directional
  derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,du,x,u,p,gamma,t)` or `Jv=vjp(v,du,x,u,p,gamma,t)`: returns the adjoint
  derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `controljac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,x,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place
For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization
For more details on this argument, see the ODEFunction documentation.

## Fields
The fields of the ODEInputFunction type directly match the names of the inputs.
"""
struct ODEInputFunction{
        iip, specialize, F, TMM, Ta, Tt, TJ, CTJ, JVP, VJP,
        JP, CJP, SP, TW, TWt, WP, TPJ, O, TCV,
        SYS, ID,
    } <: AbstractODEInputFunction{iip}
    f::F
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    controljac::CTJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    controljac_prototype::CJP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    W_prototype::WP
    paramjac::TPJ
    observed::O
    colorvec::TCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

Interface for boundary-value problem function containers.

Concrete subtypes combine a differential equation callback with boundary
condition residuals. The `iip` parameter records the in-place convention for the
dynamic function, and the `twopoint` parameter records whether the boundary
conditions are supplied as separate left/right endpoint callbacks. Boundary
condition callbacks and their Jacobians must use a convention compatible with
the stored prototypes. Concrete wrappers should document the signatures for
`f`, `bc`, `bcjac`, optional least-squares/cost callbacks, boundary residual
prototypes, and coloring metadata.
"""
abstract type AbstractBVPFunction{iip, twopoint} <: AbstractDiffEqFunction{iip} end

"""
$(TYPEDEF)

A representation of a BVP function `f`, defined by:

```math
\\frac{du}{dt} = f(u, p, t)
```

and the constraints:

```math
g(u, p, t) = 0
```

If the size of `g(u, p, t)` is different from the size of `u`, then the constraints are
interpreted as a least squares problem, i.e. the objective function is:

```math
\\min_u ‖ g_i(u, p, t) ‖^2
```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

```julia
BVPFunction{iip, specialize}(
    f, bc;
    cost = __has_cost(f) ? f.cost : nothing,
    equality = __has_equality(f) ? f.equality : nothing,
    inequality = __has_inequality(f) ? f.inequality : nothing,
    f_prototype = __has_f_prototype(f) ? f.f_prototype : nothing,
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    bcjac = __has_jac(bc) ? bc.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    bcjac_prototype = __has_jac_prototype(bc) ? bc.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    bccolorvec = __has_colorvec(f) ? bc.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing,
    twopoint::Union{Val, Bool} = Val(false)
)
```

Note that both the function `f` and boundary condition `bc` are required. `f` should
be given as `f(du,u,p,t)` or `out = f(u,p,t)`. `bc` should be given as `bc(res, u, p, t)`.
See the section on `iip` for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f` and `bc`. These include:

- `cost(u, p)`: the target to be minimized, similar with the `cost` function
  in `OptimizationFunction`. This is used to define the objective function
  of the BVP, which can be minimized by optimization solvers.
- `equality(res, u, t)`: equality constraints functions for the BVP.
- `inequality(res, u, t)`: inequality constraints functions for the BVP.
- `f_prototype`: a prototype matrix matching the type of the ODE/DAE variables in an optimal control
  problem. For example, in the ODE/DAE that describe the dynamics of the optiml control problem,
  `f_prototype` should match the type and size of the ODE/DAE variables in `f`.
- `mass_matrix`: the mass matrix `M` represented in the BVP function. Can be used
  to determine that the equation is actually a BVP for differential algebraic equation (DAE)
  if `M` is singular.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the BVP. Generally only used for testing and development of the solvers.
- `tgrad(dT,u,h,p,t)` or dT=tgrad(u,p,t): returns ``\\frac{∂f(u,p,t)}{∂t}``
- `jac(J,du,u,p,gamma,t)` or `J=jac(du,u,p,gamma,t)`: returns ``\\frac{df}{du}``
- `bcjac(J,du,u,p,gamma,t)` or `J=jac(du,u,p,gamma,t)`: returns ``\\frac{dbc}{du}``
- `jvp(Jv,v,du,u,p,gamma,t)` or `Jv=jvp(v,du,u,p,gamma,t)`: returns the directional
  derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,du,u,p,gamma,t)` or `Jv=vjp(v,du,u,p,gamma,t)`: returns the adjoint
  derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `bcjac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.
- `bccolorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `bcjac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

Additional Options:

- `twopoint`: Specify that the BVP is a two-point boundary value problem. Use `Val(true)` or
  `Val(false)` for type stability.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the BVPFunction type directly match the names of the inputs.
"""
struct BVPFunction{
        iip, specialize, twopoint, F, BF, C, EC, IC, FP, TMM, Ta, Tt, TJ, BCTJ, JVP, VJP,
        JP, BCJP, BCRP, SP, TW, TWt, TPJ, O, TCV, BCTCV,
        SYS, ID,
    } <: AbstractBVPFunction{iip, twopoint}
    f::F
    bc::BF
    cost::C
    equality::EC
    inequality::IC
    f_prototype::FP
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    bcjac::BCTJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    bcjac_prototype::BCJP
    bcresid_prototype::BCRP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    bccolorvec::BCTCV
    sys::SYS
    initialization_data::ID
end

"""
$(TYPEDEF)

A representation of a dynamical BVP function `f`, defined by:

```math
M u'' = f(u', u, p, t)
```

along with its boundary condition:

```math

```

and all of its related functions, such as the Jacobian of `f`, its gradient
with respect to time, and more. For all cases, `u0` is the initial condition,
`p` are the parameters, and `t` is the independent variable.

## Constructor

```julia
DynamicalBVPFunction{iip, specialize}(
    f, bc;
    cost = __has_cost(f) ? f.cost : nothing,
    equality = __has_equality(f) ? f.equality : nothing,
    inequality = __has_inequality(f) ? f.inequality : nothing,
    mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
    analytic = __has_analytic(f) ? f.analytic : nothing,
    tgrad= __has_tgrad(f) ? f.tgrad : nothing,
    jac = __has_jac(f) ? f.jac : nothing,
    jvp = __has_jvp(f) ? f.jvp : nothing,
    vjp = __has_vjp(f) ? f.vjp : nothing,
    jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
    sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
    paramjac = __has_paramjac(f) ? f.paramjac : nothing,
    colorvec = __has_colorvec(f) ? f.colorvec : nothing,
    sys = __has_sys(f) ? f.sys : nothing
    twopoint::Union{Val, Bool} = Val(false)
)
```

Note that only the functions `f_i` themselves are required. These functions should
be given as `f_i!(du,du,u,p,t)` or `ddu = f_i(du,u,p,t)`. See the section on `iip`
for more details on in-place vs out-of-place handling.

All of the remaining functions are optional for improving or accelerating
the usage of `f`. These include:

- `cost(du, u, p)`: the target to be minimized, similar with the `cost` function
  in `OptimizationFunction`. This is used to define the objective function
  of the BVP, which can be minimized by optimization solvers.
- `equality(res, du, u, t)`: equality constraints functions for the BVP.
- `inequality(res, du, u, t)`: inequality constraints functions for the BVP.
- `f_prototype`: a prototype matrix matching the type of the ODE/DAE variables in an optimal control
  problem. For example, in the ODE/DAE that describe the dynamics of the optiml control problem,
  `f_prototype` should match the type and size of the ODE/DAE variables in `f`.
- `mass_matrix`: the mass matrix `M_i` represented in the ODE function. Can be used
  to determine that the equation is actually a differential-algebraic equation (DAE)
  if `M` is singular. Note that in this case special solvers are required, see the
  DAE solver page for more details: <https://docs.sciml.ai/DiffEqDocs/stable/solvers/dae_solve/>.
  Must be an AbstractArray or an AbstractSciMLOperator. Should be given as a tuple
  of mass matrices, i.e. `(M_1, M_2)` for the mass matrices of equations 1 and 2
  respectively.
- `analytic(u0,p,t)`: used to pass an analytical solution function for the analytical
  solution of the ODE. Generally only used for testing and development of the solvers.
- `tgrad(dT,du,u,p,t)` or `dT=tgrad(du,u,p,t)`: returns ``\\frac{∂f(du,u,p,t)}{∂t}``
- `jac(J,du,u,p,t)` or `J=jac(du,u,p,t)`: returns ``\\frac{df}{du}``
- `jvp(Jv,v,u,p,t)` or `Jv=jvp(v,u,p,t)`: returns the directional derivative ``\\frac{df}{du} v``
- `vjp(Jv,v,u,p,t)` or `Jv=vjp(v,u,p,t)`: returns the adjoint derivative ``\\frac{df}{du}^∗ v``
- `jac_prototype`: a prototype matrix matching the type that matches the Jacobian. For example,
  if the Jacobian is tridiagonal, then an appropriately sized `Tridiagonal` matrix can be used
  as the prototype and integrators will specialize on this structure where possible. Non-structured
  sparsity patterns should use a `SparseMatrixCSC` with a correct sparsity pattern for the Jacobian.
  The default is `nothing`, which means a dense Jacobian.
- `paramjac(pJ,du,u,p,t)`: returns the parameter Jacobian ``\\frac{df}{dp}``.
- `colorvec`: a color vector according to the SparseDiffTools.jl definition for the sparsity
  pattern of the `jac_prototype`. This specializes the Jacobian construction when using
  finite differences and automatic differentiation to be computed in an accelerated manner
  based on the sparsity pattern. Defaults to `nothing`, which means a color vector will be
  internally computed on demand when required. The cost of this operation is highly dependent
  on the sparsity pattern.

## iip: In-Place vs Out-Of-Place

For more details on this argument, see the ODEFunction documentation.

## specialize: Controlling Compilation and Specialization

For more details on this argument, see the ODEFunction documentation.

## Fields

The fields of the DynamicalBVPFunction type directly match the names of the inputs.
"""
struct DynamicalBVPFunction{
        iip, specialize, twopoint, F, BF, C, EC, IC, FP, TMM, Ta, Tt, TJ, BCTJ, JVP, VJP,
        JP, BCJP, BCRP, SP, TW, TWt, TPJ, O, TCV, BCTCV,
        SYS, ID,
    } <: AbstractBVPFunction{iip, twopoint}
    f::F
    bc::BF
    cost::C
    equality::EC
    inequality::IC
    f_prototype::FP
    mass_matrix::TMM
    analytic::Ta
    tgrad::Tt
    jac::TJ
    bcjac::BCTJ
    jvp::JVP
    vjp::VJP
    jac_prototype::JP
    bcjac_prototype::BCJP
    bcresid_prototype::BCRP
    sparsity::SP
    Wfact::TW
    Wfact_t::TWt
    paramjac::TPJ
    observed::O
    colorvec::TCV
    bccolorvec::BCTCV
    sys::SYS
    initialization_data::ID
end

"""
    IntegralFunction{iip, specialize, F, T} <: AbstractIntegralFunction{iip}

A representation of an integrand `f` defined by:

```math
f(u, p)
```

For an in-place form of `f` see the `iip` section below for details on in-place or
out-of-place handling.

```julia
IntegralFunction{iip, specialize}(f, [integrand_prototype])
```

Note that only `f` is required, and in the case of inplace integrands a mutable array
`integrand_prototype` to store the result of the integrand. If `integrand_prototype` is
present for either in-place or out-of-place integrands it is used to infer the return type
of the integrand.

## iip: In-Place vs Out-Of-Place

Out-of-place functions must be of the form ``y = f(u, p)`` and in-place functions of the form
``f(y, u, p)``, where `y` is a number or array containing the output.
Since `f` is allowed to return any type (e.g. real or complex numbers or
arrays), in-place functions must provide a container `integrand_prototype` that is of the
right type and size for the variable ``y``, and the result is written to this container in-place.
When in-place forms are used, in-place array operations, i.e. broadcasting, may be used by
algorithms to reduce allocations. If `integrand_prototype` is not provided, `f` is assumed
to be out-of-place.

## specialize

This field is currently unused

## Fields

The fields of the IntegralFunction type directly match the names of the inputs.
"""
struct IntegralFunction{iip, specialize, F, T} <:
    AbstractIntegralFunction{iip}
    f::F
    integrand_prototype::T
end

"""
    BatchIntegralFunction{iip, specialize, F, T} <: AbstractIntegralFunction{iip}

A batched representation of an (non-batched) integrand `f(u, p)` that can be
evaluated at multiple points simultaneously using threads, the gpu, or
distributed memory defined by:

```math
by = bf(bu, p)
```

Here we prefix variables with `b` to indicate they are batched variables, which
implies that they are arrays whose **last** dimension is reserved for batching
different evaluation points, or function values, and may be of a variable
length. ``bu`` is an array whose elements correspond to distinct evaluation
points to `f`,  and `bf` is a function to evaluate `f` 'point-wise' so that
`f(bu[..., i], p) == bf(bu, p)[..., i]`. For example, a simple batching implementation
of a scalar, univariate function is via broadcasting: `bf(bu, p) = f.(bu, Ref(p))`,
although this interface exists in order to allow user parallelization.
In general, the integration algorithm is allowed to vary the number of
evaluation points between subsequent calls to `bf`.

For an in-place form of `bf` see the `iip` section below for details on in-place
or out-of-place handling.

```julia
BatchIntegralFunction{iip, specialize}(
    bf, [integrand_prototype]; max_batch = typemax(Int)
)
```
Note that only `bf` is required, and in the case of inplace integrands a mutable
array `integrand_prototype` to store a batch of integrand evaluations, with
a last "batching" dimension.

The keyword `max_batch` is used to set a soft limit on the number of points to
batch at the same time so that memory usage is controlled.

If `integrand_prototype` is present for either in-place or out-of-place integrands it is
used to infer the return type of the integrand.

## iip: In-Place vs Out-Of-Place

Out-of-place functions must be of the form `by = bf(bu, p)` and in-place
functions of the form `bf(by, bu, p)` where `by` is a batch array containing the
output. Since the algorithm may vary the number of points to batch, the batching
dimension can be of any length, including zero, and since `bf` is allowed to
return arrays of any type (e.g. real or complex) or size, in-place functions
must provide a container `integrand_prototype` of the desired type and size for
`by`. If `integrand_prototype` is not provided, `bf` is assumed to be
out-of-place.

In the out-of-place case, we require `f(bu[..., i], p) == bf(bu, p)[..., i]`,
and certain algorithms, such as those implemented in C, may infer the type or
shape of `by` by calling `bf` with an empty array of input points, i.e. `bu`
with `size(bu)[end] == 0`. Then it is expected for the resulting `by` to have
the same type and `size(by)[begin:end-1]` for all subsequent calls.

When the in-place form is used, we require `f(by[..., i], bu[..., i], p) ==
bf(by, bu, p)[..., i]` and `size(by)[begin:end-1] ==
size(integrand_prototype)[begin:end-1]`. The algorithm should always pass the
integrand `by` arrays that are `similar` to `integrand_prototype`, and may use
views and in-place array operations to reduce allocations.

## specialize

This field is currently unused

## Fields

The fields of the BatchIntegralFunction type are `f`, corresponding to `bf`
above, and `integrand_prototype`.
"""
struct BatchIntegralFunction{iip, specialize, F, T} <:
    AbstractIntegralFunction{iip}
    f::F
    integrand_prototype::T
    max_batch::Int
end

######### Backwards Compatibility Overloads

(f::ODEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

function (f::ODEFunction)(du, u, p::DespecializedParameters, t)
    if f.f isa FunctionWrappersWrappers.FunctionWrappersWrapper
        return f.f(du, u, p, t)
    end
    return invoke_with_despecialized_parameters(f, (du, u, p, t), p, Val(3))
end

function (f::ODEFunction)(u, p::DespecializedParameters, t)
    if f.f isa FunctionWrappersWrappers.FunctionWrappersWrapper
        return f.f(u, p, t)
    end
    return invoke_with_despecialized_parameters(f, (u, p, t), p, Val(2))
end

@static if isdefined(SciMLOperators, :isv1)
    function (f::ODEFunction)(du, u, p, t)
        if f.f isa AbstractSciMLOperator
            f.f(du, u, u, p, t)
        else
            f.f(du, u, p, t)
        end
    end

    function (f::ODEFunction)(u, p, t)
        if f.f isa AbstractSciMLOperator
            f.f(u, u, p, t)
        else
            f.f(u, p, t)
        end
    end
end

(f::NonlinearFunction)(args...) = f.f(args...)

Base.@inline function _invoke_nonlinear_function(f, args)
    return invoke_with_despecialized_parameters(f.f, args)
end

(f::NonlinearFunction{false})(u, p::DespecializedParameters) =
    _invoke_nonlinear_function(f, (u, p))

(f::NonlinearFunction{true})(du, u, p::DespecializedParameters) =
    _invoke_nonlinear_function(f, (du, u, p))

(f::NonlinearFunction{false})(u, p::DespecializedParameters, λ) =
    _invoke_nonlinear_function(f, (u, p, λ))

(f::NonlinearFunction{true})(du, u, p::DespecializedParameters, λ) =
    _invoke_nonlinear_function(f, (du, u, p, λ))
(f::HomotopyNonlinearFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::IntervalNonlinearFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::IntegralFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::BatchIntegralFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

function (f::DynamicalODEFunction)(u, p, t)
    f1 = invoke_with_despecialized_parameters(f.f1, (u.x[1], u.x[2], p, t))
    f2 = invoke_with_despecialized_parameters(f.f2, (u.x[1], u.x[2], p, t))
    return ArrayPartition(f1, f2)
end
function (f::DynamicalODEFunction)(du, u, p, t)
    invoke_with_despecialized_parameters(f.f1, (du.x[1], u.x[1], u.x[2], p, t))
    return invoke_with_despecialized_parameters(
        f.f2, (du.x[2], u.x[1], u.x[2], p, t)
    )
end

function (f::DynamicalSDEFunction)(u, p, t)
    f1 = invoke_with_despecialized_parameters(f.f1, (u.x[1], u.x[2], p, t))
    f2 = invoke_with_despecialized_parameters(f.f2, (u.x[1], u.x[2], p, t))
    return ArrayPartition(f1, f2)
end
function (f::DynamicalSDEFunction)(du, u, p, t)
    invoke_with_despecialized_parameters(f.f1, (du.x[1], u.x[1], u.x[2], p, t))
    return invoke_with_despecialized_parameters(
        f.f2, (du.x[2], u.x[1], u.x[2], p, t)
    )
end

(f::SplitFunction)(u, p, t) =
    invoke_with_despecialized_parameters(f.f1, (u, p, t)) +
    invoke_with_despecialized_parameters(f.f2, (u, p, t))
function (f::SplitFunction)(du, u, p, t)
    if f._func_cache === nothing
        throw(
            ArgumentError(
                string(
                    "In-place SplitFunction evaluation requires `_func_cache`. ",
                    "Build the problem with `SplitODEProblem(f1, f2, u0, tspan)` or ",
                    "`ODEProblem(split_function, u0, tspan)` so the cache is allocated ",
                    "from `u0`. A bare `SplitFunction(f1, f2)` has no buffer until then."
                )
            )
        )
    end
    tmp = get_tmp(f._func_cache, du)
    invoke_with_despecialized_parameters(f.f1, (tmp, u, p, t))
    # `du` is the caller's buffer and is reused across calls, so components that `f2`
    # leaves alone would otherwise accumulate their old values.
    fill!(du, false)
    invoke_with_despecialized_parameters(f.f2, (du, u, p, t))
    return du .+= tmp
end

(f::DiscreteFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::ImplicitDiscreteFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::DAEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::DDEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::ODEInputFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

function (f::DynamicalDDEFunction)(u, h, p, t)
    f1 = invoke_with_despecialized_parameters(f.f1, (u.x[1], u.x[2], h, p, t))
    f2 = invoke_with_despecialized_parameters(f.f2, (u.x[1], u.x[2], h, p, t))
    return ArrayPartition(f1, f2)
end
function (f::DynamicalDDEFunction)(du, u, h, p, t)
    invoke_with_despecialized_parameters(f.f1, (du.x[1], u.x[1], u.x[2], h, p, t))
    return invoke_with_despecialized_parameters(
        f.f2, (du.x[2], u.x[1], u.x[2], h, p, t)
    )
end
function Base.getproperty(f::DynamicalDDEFunction, name::Symbol)
    if name === :f
        # Use the f property as an alias for calling the function itself, so DynamicalDDEFunction fits the same interface as DDEFunction as expected by the ODEFunctionWrapper in DelayDiffEq.jl.
        return f
    end
    return getfield(f, name)
end

(f::SDEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

@static if isdefined(SciMLOperators, :isv1)
    function (f::SDEFunction)(du, u, p, t)
        if f.f isa AbstractSciMLOperator
            invoke_with_despecialized_parameters(f.f, (du, u, u, p, t))
        else
            invoke_with_despecialized_parameters(f.f, (du, u, p, t))
        end
    end

    function (f::SDEFunction)(u, p, t)
        if f.f isa AbstractSciMLOperator
            invoke_with_despecialized_parameters(f.f, (u, u, p, t))
        else
            invoke_with_despecialized_parameters(f.f, (u, p, t))
        end
    end
end

(f::SDDEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::SplitSDEFunction)(u, p, t) =
    invoke_with_despecialized_parameters(f.f1, (u, p, t)) +
    invoke_with_despecialized_parameters(f.f2, (u, p, t))

function (f::SplitSDEFunction)(du, u, p, t)
    tmp = get_tmp(f._func_cache, du)
    invoke_with_despecialized_parameters(f.f1, (tmp, u, p, t))
    # `du` is the caller's buffer and is reused across calls, so components that `f2`
    # leaves alone would otherwise accumulate their old values.
    fill!(du, false)
    invoke_with_despecialized_parameters(f.f2, (du, u, p, t))
    return du .+= tmp
end

(f::RODEFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

(f::BVPFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
(f::DynamicalBVPFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)

######### Basic Constructor

function ODEFunction{iip, specialize}(
        f;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        W_prototype = __has_W_prototype(f) ? f.W_prototype : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        vjp_p = __has_vjp_p(f) ? f.vjp_p : nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initializeprob = __has_initializeprob(f) ? f.initializeprob : nothing,
        update_initializeprob! = __has_update_initializeprob!(f) ?
            f.update_initializeprob! : nothing,
        initializeprobmap = __has_initializeprobmap(f) ? f.initializeprobmap : nothing,
        initializeprobpmap = __has_initializeprobpmap(f) ? f.initializeprobpmap : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing,
        nlstep_data = __has_nlstep_data(f) ? f.nlstep_data : nothing
    ) where {
        iip,
        specialize,
    }
    callable = f isa ODEFunction ? f.f : f

    if mass_matrix === I && callable isa Tuple
        mass_matrix = ((I for i in 1:length(callable))...,)
    end

    if (specialize === FunctionWrapperSpecialize) &&
            !(callable isa FunctionWrappersWrappers.FunctionWrappersWrapper)
        error("FunctionWrapperSpecialize must be used on the problem constructor for access to u0, p, and t types!")
    end

    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    jaciip = jac !== nothing ? isinplace(jac, 4, "jac", iip) : iip
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 4, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 5, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 5, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 5, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 5, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 4, "paramjac", iip) : iip
    vjp_piip = vjp_p !== nothing ? isinplace(vjp_p, 5, "vjp_p", iip) : iip

    nonconforming = (
        jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip, vjp_piip,
    ) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["jac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t", "paramjac", "vjp_p"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = f isa ODEFunction ? callable : prepare_function(callable)


    initdata = reconstruct_initialization_data(
        initialization_data, initializeprob, update_initializeprob!,
        initializeprobmap, initializeprobpmap
    )

    return if specialize === NoSpecialize
        ODEFunction{
            iip, specialize,
            Any, Any, Any, Any,
            Any, Any, Any, typeof(jac_prototype),
            typeof(sparsity), Any, Any, typeof(W_prototype), Any,
            Any,
            Any,
            typeof(_colorvec),
            typeof(sys), Union{Nothing, OverrideInitData}, Union{Nothing, ODENLStepData},
        }(
            _f, mass_matrix, analytic, tgrad, jac,
            jvp, vjp, jac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac, vjp_p,
            observed, _colorvec, sys, initdata, nlstep_data
        )
    elseif specialize === false
        ODEFunction{
            iip, FunctionWrapperSpecialize,
            typeof(_f), typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t), typeof(W_prototype),
            typeof(paramjac),
            typeof(vjp_p),
            typeof(observed),
            typeof(_colorvec),
            typeof(sys), typeof(initdata), typeof(nlstep_data),
        }(
            _f, mass_matrix,
            analytic, tgrad, jac,
            jvp, vjp, jac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac, vjp_p,
            observed, _colorvec, sys, initdata, nlstep_data
        )
    else
        widen_metadata = f isa ODEFunction &&
            (
            specialize === AutoSpecialize || specialize === AutoDespecialize ||
                specialize === AutoRespecialize
        )
        initdata_type = widen_metadata ? Union{Nothing, OverrideInitData} : typeof(initdata)
        nlstep_data_type = widen_metadata ? Union{Nothing, ODENLStepData} : typeof(nlstep_data)
        ODEFunction{
            iip, specialize,
            typeof(_f), typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t), typeof(W_prototype),
            typeof(paramjac),
            typeof(vjp_p),
            typeof(observed),
            typeof(_colorvec),
            typeof(sys), initdata_type, nlstep_data_type,
        }(
            _f, mass_matrix, analytic, tgrad,
            jac, jvp, vjp, jac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac, vjp_p,
            observed, _colorvec, sys, initdata, nlstep_data
        )
    end
end

function ODEFunction{iip}(f; kwargs...) where {iip}
    return ODEFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
ODEFunction{iip}(f::ODEFunction; kwargs...) where {iip} = f
ODEFunction(f; kwargs...) = ODEFunction{isinplace(f, 4), DEFAULT_SPECIALIZATION}(f; kwargs...)
ODEFunction(f::ODEFunction; kwargs...) = f

function unwrapped_f(f::ODEFunction, newf = unwrapped_f(f.f))
    return if specialization(f) === NoSpecialize
        ODEFunction{
            isinplace(f), specialization(f), Any, Any, Any,
            Any, Any, Any, Any, typeof(f.jac_prototype),
            typeof(f.sparsity), Any, Any, Any, Any,
            Any,
            Any, typeof(f.colorvec),
            typeof(f.sys), Union{Nothing, OverrideInitData}, Union{Nothing, ODENLStepData},
        }(
            newf, f.mass_matrix, f.analytic, f.tgrad, f.jac,
            f.jvp, f.vjp, f.jac_prototype, f.sparsity, f.Wfact,
            f.Wfact_t, f.W_prototype, f.paramjac, f.vjp_p,
            f.observed, f.colorvec, f.sys, f.initialization_data, f.nlstep_data
        )
    elseif specialization(f) === AutoSpecialize
        ODEFunction{
            isinplace(f), specialization(f), typeof(newf), typeof(f.mass_matrix),
            typeof(f.analytic), typeof(f.tgrad),
            typeof(f.jac), typeof(f.jvp), typeof(f.vjp), typeof(f.jac_prototype),
            typeof(f.sparsity), typeof(f.Wfact), typeof(f.Wfact_t), typeof(f.W_prototype),
            typeof(f.paramjac),
            typeof(f.vjp_p),
            typeof(f.observed), typeof(f.colorvec),
            typeof(f.sys), typeof(f.initialization_data), typeof(f.nlstep_data),
        }(
            newf, f.mass_matrix, f.analytic, f.tgrad, f.jac,
            f.jvp, f.vjp, f.jac_prototype, f.sparsity, f.Wfact,
            f.Wfact_t, f.W_prototype, f.paramjac, f.vjp_p,
            f.observed, f.colorvec, f.sys, f.initialization_data, f.nlstep_data
        )
    else
        ODEFunction{
            isinplace(f), specialization(f), typeof(newf), typeof(f.mass_matrix),
            typeof(f.analytic), typeof(f.tgrad),
            typeof(f.jac), typeof(f.jvp), typeof(f.vjp), typeof(f.jac_prototype),
            typeof(f.sparsity), typeof(f.Wfact), typeof(f.Wfact_t), typeof(f.W_prototype),
            typeof(f.paramjac),
            typeof(f.vjp_p),
            typeof(f.observed), typeof(f.colorvec),
            typeof(f.sys), typeof(f.initialization_data), typeof(f.nlstep_data),
        }(
            newf, f.mass_matrix, f.analytic, f.tgrad, f.jac,
            f.jvp, f.vjp, f.jac_prototype, f.sparsity, f.Wfact,
            f.Wfact_t, f.W_prototype, f.paramjac, f.vjp_p,
            f.observed, f.colorvec, f.sys, f.initialization_data, f.nlstep_data
        )
    end
end

"""
$(SIGNATURES)

Converts a NonlinearFunction into an ODEFunction.
"""
function ODEFunction(f::NonlinearFunction)
    iip = isinplace(f)
    return ODEFunction{iip}(f)
end

function ODEFunction{iip}(f::NonlinearFunction) where {iip}
    _f = iip ? (du, u, p, t) -> (f.f(du, u, p); nothing) : (u, p, t) -> f.f(u, p)
    if f.analytic !== nothing
        _analytic = (u0, p, t) -> f.analytic(u0, p)
    else
        _analytic = nothing
    end
    if f.jac !== nothing
        _jac = iip ? (J, u, p, t) -> (f.jac(J, u, p); nothing) : (u, p, t) -> f.jac(u, p)
    else
        _jac = nothing
    end
    if f.jvp !== nothing
        _jvp = iip ? (Jv, u, p, t) -> (f.jvp(Jv, u, p); nothing) : (u, p, t) -> f.jvp(u, p)
    else
        _jvp = nothing
    end
    if f.vjp !== nothing
        _vjp = iip ? (vJ, u, p, t) -> (f.vjp(vJ, u, p); nothing) : (u, p, t) -> f.vjp(u, p)
    else
        _vjp = nothing
    end

    return ODEFunction{iip, specialization(f)}(
        _f;
        f.mass_matrix,
        analytic = _analytic,
        jac = _jac,
        jvp = _jvp,
        vjp = _vjp,
        f.jac_prototype,
        f.sparsity,
        f.paramjac,
        f.sys,
        f.observed,
        f.colorvec,
        f.initialization_data
    )
end

"""
$(SIGNATURES)

Converts an ODEFunction into a NonlinearFunction.
"""
function NonlinearFunction(f::ODEFunction)
    iip = isinplace(f)
    return NonlinearFunction{iip}(f)
end

function NonlinearFunction{iip}(f::ODEFunction) where {iip}
    _f = iip ? (du, u, p) -> (f.f(du, u, p, Inf); nothing) : (u, p) -> f.f(u, p, Inf)
    if f.analytic !== nothing
        _analytic = (u0, p) -> f.analytic(u0, p, Inf)
    else
        _analytic = nothing
    end
    if f.jac !== nothing
        _jac = iip ? (J, u, p) -> (f.jac(J, u, p, Inf); nothing) :
            (u, p) -> f.jac(u, p, Inf)
    else
        _jac = nothing
    end
    if f.jvp !== nothing
        _jvp = iip ? (Jv, u, p) -> (f.jvp(Jv, u, p, Inf); nothing) :
            (u, p) -> f.jvp(u, p, Inf)
    else
        _jvp = nothing
    end
    if f.vjp !== nothing
        _vjp = iip ? (vJ, u, p) -> (f.vjp(vJ, u, p, Inf); nothing) :
            (u, p) -> f.vjp(u, p, Inf)
    else
        _vjp = nothing
    end

    return NonlinearFunction{iip, specialization(f)}(
        _f;
        analytic = _analytic,
        jac = _jac,
        jvp = _jvp,
        vjp = _vjp,
        f.jac_prototype,
        f.sparsity,
        f.paramjac,
        f.sys,
        f.observed,
        f.colorvec,
        f.initialization_data
    )
end

function unwrapped_f(f::NonlinearFunction, newf = unwrapped_f(f.f))
    if specialization(f) === NoSpecialize
        return NonlinearFunction{
            isinplace(f), specialization(f), Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any,
            typeof(f.colorvec), Any, Any, Any,
        }(
            newf, f.mass_matrix,
            f.analytic, f.tgrad, f.jac,
            f.jvp, f.vjp, f.jac_prototype,
            f.sparsity, f.Wfact,
            f.Wfact_t, f.paramjac,
            f.observed, f.colorvec, f.sys,
            f.resid_prototype, f.initialization_data
        )
    else
        return NonlinearFunction{
            isinplace(f), specialization(f), typeof(newf),
            typeof(f.mass_matrix), typeof(f.analytic), typeof(f.tgrad),
            typeof(f.jac), typeof(f.jvp), typeof(f.vjp), typeof(f.jac_prototype),
            typeof(f.sparsity), typeof(f.Wfact), typeof(f.Wfact_t),
            typeof(f.paramjac),
            typeof(f.observed), typeof(f.colorvec),
            typeof(f.sys), typeof(f.resid_prototype), typeof(f.initialization_data),
        }(
            newf, f.mass_matrix,
            f.analytic, f.tgrad, f.jac,
            f.jvp, f.vjp, f.jac_prototype,
            f.sparsity, f.Wfact,
            f.Wfact_t, f.paramjac,
            f.observed, f.colorvec, f.sys,
            f.resid_prototype, f.initialization_data
        )
    end
end

@add_kwonly function SplitFunction(
        f1, f2, mass_matrix, _func_cache, analytic, tgrad, jac, jvp,
        vjp, jac_prototype, W_prototype, sparsity, Wfact, Wfact_t, paramjac,
        observed, colorvec, sys, initializeprob = nothing, update_initializeprob! = nothing,
        initializeprobmap = nothing, initializeprobpmap = nothing, initialization_data = nothing, nlstep_data = nothing
    )
    f1 = ODEFunction(f1)
    f2 = ODEFunction(f2)

    if !(f1 isa AbstractSciMLOperator || f1.f isa AbstractSciMLOperator) &&
            isinplace(f1) != isinplace(f2)
        throw(NonconformingFunctionsError(["f2"]))
    end

    initdata = reconstruct_initialization_data(
        initialization_data, initializeprob, update_initializeprob!,
        initializeprobmap, initializeprobpmap
    )

    SplitFunction{
        isinplace(f2), FullSpecialize, typeof(f1), typeof(f2),
        typeof(mass_matrix),
        typeof(_func_cache), typeof(analytic), typeof(tgrad), typeof(jac), typeof(jvp),
        typeof(vjp), typeof(jac_prototype), typeof(W_prototype), typeof(sparsity),
        typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed), typeof(colorvec),
        typeof(sys), typeof(initdata), typeof(nlstep_data),
    }(
        f1, f2, mass_matrix,
        _func_cache, analytic, tgrad, jac, jvp, vjp,
        jac_prototype, W_prototype, sparsity, Wfact, Wfact_t, paramjac, observed, colorvec, sys,
        initdata, nlstep_data
    )
end
function SplitFunction{iip, specialize}(
        f1, f2;
        mass_matrix = __has_mass_matrix(f1) ?
            f1.mass_matrix : I,
        _func_cache = nothing,
        analytic = __has_analytic(f1) ? f1.analytic :
            nothing,
        tgrad = __has_tgrad(f1) ? f1.tgrad : nothing,
        jac = __has_jac(f1) ? f1.jac : nothing,
        jvp = __has_jvp(f1) ? f1.jvp : nothing,
        vjp = __has_vjp(f1) ? f1.vjp : nothing,
        jac_prototype = __has_jac_prototype(f1) ?
            f1.jac_prototype :
            nothing,
        W_prototype = __has_W_prototype(f1) ?
            f1.W_prototype :
            nothing,
        sparsity = __has_sparsity(f1) ? f1.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f1) ? f1.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f1) ? f1.Wfact_t : nothing,
        paramjac = __has_paramjac(f1) ? f1.paramjac :
            nothing,
        observed = __has_observed(f1) ? f1.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f1) ? f1.colorvec :
            nothing,
        sys = __has_sys(f1) ? f1.sys : nothing,
        initializeprob = __has_initializeprob(f1) ? f1.initializeprob : nothing,
        update_initializeprob! = __has_update_initializeprob!(f1) ?
            f1.update_initializeprob! : nothing,
        initializeprobmap = __has_initializeprobmap(f1) ? f1.initializeprobmap : nothing,
        initializeprobpmap = __has_initializeprobpmap(f1) ? f1.initializeprobpmap : nothing,
        nlstep_data = __has_nlstep_data(f1) ? f1.nlstep_data : nothing,
        initialization_data = __has_initialization_data(f1) ? f1.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }

    initdata = reconstruct_initialization_data(
        initialization_data, initializeprob, update_initializeprob!,
        initializeprobmap, initializeprobpmap
    )

    return if specialize === NoSpecialize
        SplitFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Union{Nothing, OverrideInitData}, Union{Nothing, ODENLStepData},
        }(
            f1, f2, mass_matrix, _func_cache,
            analytic,
            tgrad, jac, jvp, vjp, jac_prototype, W_prototype,
            sparsity, Wfact, Wfact_t, paramjac,
            observed, colorvec, sys, initdata, nlstep_data
        )
    else
        SplitFunction{
            iip, specialize, typeof(f1), typeof(f2), typeof(mass_matrix),
            typeof(_func_cache), typeof(analytic),
            typeof(tgrad), typeof(jac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(W_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(colorvec),
            typeof(sys), typeof(initdata), typeof(nlstep_data),
        }(
            f1, f2,
            mass_matrix, _func_cache, analytic, tgrad, jac,
            jvp, vjp, jac_prototype, W_prototype,
            sparsity, Wfact, Wfact_t, paramjac, observed, colorvec, sys,
            initdata, nlstep_data
        )
    end
end

SplitFunction(f1, f2; kwargs...) = SplitFunction{isinplace(f2, 4)}(f1, f2; kwargs...)
function SplitFunction{iip}(f1, f2; kwargs...) where {iip}
    return SplitFunction{iip, DEFAULT_SPECIALIZATION}(
        ODEFunction{iip}(f1), ODEFunction{iip}(f2);
        kwargs...
    )
end
SplitFunction(f::SplitFunction; kwargs...) = f

@add_kwonly function DynamicalODEFunction{iip}(
        f1, f2, mass_matrix, analytic, tgrad, jac,
        jvp, vjp, jac_prototype, sparsity, Wfact,
        Wfact_t, paramjac,
        observed, colorvec, sys, initialization_data = nothing
    ) where {iip}
    f1 = f1 isa AbstractSciMLOperator ? f1 : ODEFunction{iip}(f1)
    f2 = ODEFunction{iip}(f2)

    if isinplace(f1) != isinplace(f2)
        throw(NonconformingFunctionsError(["f2"]))
    end
    DynamicalODEFunction{
        isinplace(f2), FullSpecialize, typeof(f1), typeof(f2),
        typeof(mass_matrix),
        typeof(analytic), typeof(tgrad), typeof(jac), typeof(jvp),
        typeof(vjp),
        typeof(jac_prototype), typeof(sparsity),
        typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
        typeof(colorvec),
        typeof(sys), typeof(initialization_data),
    }(
        f1, f2, mass_matrix, analytic, tgrad, jac, jvp,
        vjp, jac_prototype, sparsity, Wfact, Wfact_t,
        paramjac, observed,
        colorvec, sys, initialization_data
    )
end

function DynamicalODEFunction{iip, specialize}(
        f1, f2;
        mass_matrix = __has_mass_matrix(f1) ?
            f1.mass_matrix : I,
        analytic = __has_analytic(f1) ? f1.analytic :
            nothing,
        tgrad = __has_tgrad(f1) ? f1.tgrad : nothing,
        jac = __has_jac(f1) ? f1.jac : nothing,
        jvp = __has_jvp(f1) ? f1.jvp : nothing,
        vjp = __has_vjp(f1) ? f1.vjp : nothing,
        jac_prototype = __has_jac_prototype(f1) ?
            f1.jac_prototype : nothing,
        sparsity = __has_sparsity(f1) ? f1.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f1) ? f1.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f1) ? f1.Wfact_t :
            nothing,
        paramjac = __has_paramjac(f1) ? f1.paramjac :
            nothing,
        observed = __has_observed(f1) ? f1.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f1) ? f1.colorvec :
            nothing,
        sys = __has_sys(f1) ? f1.sys : nothing,
        initialization_data = __has_initialization_data(f1) ? f1.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }


    return if specialize === NoSpecialize
        DynamicalODEFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any,
        }(
            f1, f2, mass_matrix,
            analytic,
            tgrad,
            jac, jvp, vjp,
            jac_prototype,
            sparsity,
            Wfact, Wfact_t, paramjac,
            observed, colorvec, sys, initialization_data
        )
    else
        DynamicalODEFunction{
            iip, specialize, typeof(f1), typeof(f2), typeof(mass_matrix),
            typeof(analytic),
            typeof(tgrad), typeof(jac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(colorvec), typeof(sys), typeof(initialization_data),
        }(
            f1, f2, mass_matrix, analytic, tgrad, jac, jvp,
            vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, observed,
            colorvec, sys, initialization_data
        )
    end
end

function DynamicalODEFunction(f1, f2 = nothing; kwargs...)
    return DynamicalODEFunction{isinplace(f1, 5)}(f1, f2; kwargs...)
end
function DynamicalODEFunction{iip}(f1, f2; kwargs...) where {iip}
    return DynamicalODEFunction{iip, DEFAULT_SPECIALIZATION}(
        ODEFunction{iip}(f1),
        ODEFunction{iip}(f2); kwargs...
    )
end
DynamicalODEFunction(f::DynamicalODEFunction; kwargs...) = f

function DiscreteFunction{iip, specialize}(
        f;
        analytic = __has_analytic(f) ? f.analytic :
            nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    _f = prepare_function(f)


    return if specialize === NoSpecialize
        DiscreteFunction{iip, specialize, Any, Any, Any, Any, Any}(
            _f, analytic,
            observed, sys, initialization_data
        )
    else
        DiscreteFunction{
            iip, specialize, typeof(_f), typeof(analytic),
            typeof(observed), typeof(sys), typeof(initialization_data),
        }(
            _f,
            analytic, observed, sys, initialization_data
        )
    end
end

function DiscreteFunction{iip}(f; kwargs...) where {iip}
    return DiscreteFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
DiscreteFunction{iip}(f::DiscreteFunction; kwargs...) where {iip} = f
function DiscreteFunction(f; kwargs...)
    return DiscreteFunction{isinplace(f, 4), DEFAULT_SPECIALIZATION}(f; kwargs...)
end
DiscreteFunction(f::DiscreteFunction; kwargs...) = f

function unwrapped_f(f::DiscreteFunction, newf = unwrapped_f(f.f))
    specialize = specialization(f)

    return if specialize === NoSpecialize
        DiscreteFunction{
            isinplace(f), specialize, Any, Any,
            Any, Any, Any,
        }(newf, f.analytic, f.observed, f.sys)
    else
        DiscreteFunction{
            isinplace(f), specialize, typeof(newf), typeof(f.analytic),
            typeof(f.observed), typeof(f.sys), typeof(f.initialization_data),
        }(
            newf, f.analytic,
            f.observed, f.sys, f.initialization_data
        )
    end
end

function ImplicitDiscreteFunction{iip, specialize}(
        f;
        analytic = __has_analytic(f) ?
            f.analytic :
            nothing,
        observed = __has_observed(f) ?
            f.observed :
            DEFAULT_OBSERVED,
        resid_prototype = __has_resid_prototype(f) ?
            f.resid_prototype :
            nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    _f = prepare_function(f)


    return if specialize === NoSpecialize
        ImplicitDiscreteFunction{iip, specialize, Any, Any, Any, Any, Any, Any}(
            _f,
            analytic,
            observed,
            sys,
            resid_prototype,
            initialization_data
        )
    else
        ImplicitDiscreteFunction{
            iip, specialize, typeof(_f), typeof(analytic),
            typeof(observed), typeof(sys), typeof(resid_prototype),
            typeof(initialization_data),
        }(
            _f, analytic, observed, sys, resid_prototype, initialization_data
        )
    end
end

function ImplicitDiscreteFunction{iip}(f; kwargs...) where {iip}
    return ImplicitDiscreteFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
ImplicitDiscreteFunction{iip}(f::ImplicitDiscreteFunction; kwargs...) where {iip} = f
function ImplicitDiscreteFunction(
        f; resid_prototype = __has_resid_prototype(f) ? f.resid_prototype : nothing,
        kwargs...
    )
    return ImplicitDiscreteFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f; resid_prototype, kwargs...)
end
ImplicitDiscreteFunction(f::ImplicitDiscreteFunction; kwargs...) = f

function unwrapped_f(f::ImplicitDiscreteFunction, newf = unwrapped_f(f.f))
    specialize = specialization(f)

    return if specialize === NoSpecialize
        ImplicitDiscreteFunction{
            isinplace(f, 5), specialize, Any, Any, Any,
            Any, Any, Any,
        }(
            newf, f.analytic, f.observed, f.sys, f.resid_prototype, f.initialization_data
        )
    else
        ImplicitDiscreteFunction{
            isinplace(f, 5), specialize, typeof(newf),
            typeof(f.analytic),
            typeof(f.observed), typeof(f.sys), typeof(resid_prototype), typeof(f.initialization_data),
        }(
            newf,
            f.analytic, f.observed, f.sys, f.resid_prototype, f.initialization_data
        )
    end
end

function SDEFunction{iip, specialize}(
        f, g;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        ggprime = nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    giip = isinplace(g, 4, "g", iip)
    jaciip = jac !== nothing ? isinplace(jac, 4, "jac", iip) : iip
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 4, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 5, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 5, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 5, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 5, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 4, "paramjac", iip) : iip

    nonconforming = (
        giip, jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip,
    ) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["g", "jac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t", "paramjac"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)
    _g = prepare_function(g)


    return if specialize === NoSpecialize
        SDEFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any,
            typeof(_colorvec), typeof(sys), Any,
        }(
            _f, _g, mass_matrix, analytic,
            tgrad, jac, jvp, vjp,
            jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, ggprime, observed,
            _colorvec, sys, initialization_data
        )
    else
        SDEFunction{
            iip, specialize, typeof(_f), typeof(_g),
            typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t),
            typeof(paramjac), typeof(ggprime), typeof(observed), typeof(_colorvec),
            typeof(sys), typeof(initialization_data),
        }(
            _f, _g, mass_matrix,
            analytic, tgrad, jac,
            jvp, vjp,
            jac_prototype,
            sparsity, Wfact,
            Wfact_t,
            paramjac, ggprime,
            observed, _colorvec,
            sys, initialization_data
        )
    end
end

function unwrapped_f(
        f::SDEFunction, newf = unwrapped_f(f.f),
        newg = unwrapped_f(f.g)
    )
    specialize = specialization(f)

    return if specialize === NoSpecialize
        SDEFunction{
            isinplace(f), specialize, Any, Any,
            typeof(f.mass_matrix), Any, Any,
            Any, Any, Any, typeof(f.jac_prototype),
            typeof(f.sparsity), Any, Any,
            Any, Any,
            typeof(f.observed), typeof(f.colorvec), typeof(f.sys), Any,
        }(
            newf, newg,
            f.mass_matrix,
            f.analytic,
            f.tgrad, f.jac,
            f.jvp, f.vjp,
            f.jac_prototype,
            f.sparsity,
            f.Wfact,
            f.Wfact_t,
            f.paramjac,
            f.ggprime,
            f.observed,
            f.colorvec,
            f.sys, f.initialization_data
        )
    else
        SDEFunction{
            isinplace(f), specialize, typeof(newf), typeof(newg),
            typeof(f.mass_matrix), typeof(f.analytic), typeof(f.tgrad),
            typeof(f.jac), typeof(f.jvp), typeof(f.vjp), typeof(f.jac_prototype),
            typeof(f.sparsity), typeof(f.Wfact), typeof(f.Wfact_t),
            typeof(f.paramjac), typeof(f.ggprime),
            typeof(f.observed), typeof(f.colorvec), typeof(f.sys),
            typeof(f.initialization_data),
        }(
            newf, newg,
            f.mass_matrix,
            f.analytic,
            f.tgrad, f.jac,
            f.jvp, f.vjp,
            f.jac_prototype,
            f.sparsity,
            f.Wfact,
            f.Wfact_t,
            f.paramjac,
            f.ggprime,
            f.observed,
            f.colorvec,
            f.sys,
            f.initialization_data
        )
    end
end

function SDEFunction{iip}(f, g; kwargs...) where {iip}
    return SDEFunction{iip, DEFAULT_SPECIALIZATION}(f, g; kwargs...)
end
SDEFunction{iip}(f::SDEFunction, g; kwargs...) where {iip} = f
function SDEFunction(f, g; kwargs...)
    return SDEFunction{isinplace(f, 4), DEFAULT_SPECIALIZATION}(f, g; kwargs...)
end
SDEFunction(f::SDEFunction; kwargs...) = f

function _check_diffusion_iip(g, iip)
    isinplace(g, 4, "g", iip) == iip || throw(NonconformingFunctionsError(["g"]))
    return nothing
end

@add_kwonly function SplitSDEFunction(
        f1, f2, g, mass_matrix, _func_cache, analytic, tgrad, jac,
        jvp, vjp,
        jac_prototype, sparsity, Wfact, Wfact_t, paramjac, observed,
        colorvec, sys, initialization_data = nothing
    )
    iip = isinplace(f2, 4)
    _check_diffusion_iip(g, iip)
    f1 = f1 isa AbstractSciMLOperator ? f1 : SDEFunction{iip}(f1, g)
    f2 = SDEFunction{iip}(f2, g)

    SplitSDEFunction{
        iip, FullSpecialize, typeof(f1), typeof(f2), typeof(g), typeof(mass_matrix),
        typeof(_func_cache), typeof(analytic), typeof(tgrad), typeof(jac), typeof(jvp),
        typeof(vjp), typeof(jac_prototype), typeof(sparsity),
        typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
        typeof(colorvec),
        typeof(sys), typeof(initialization_data),
    }(
        f1, f2, g, mass_matrix, _func_cache, analytic, tgrad, jac, jvp, vjp,
        jac_prototype, sparsity, Wfact, Wfact_t, paramjac, observed, colorvec, sys,
        initialization_data
    )
end

function SplitSDEFunction{iip, specialize}(
        f1, f2, g;
        mass_matrix = __has_mass_matrix(f1) ?
            f1.mass_matrix :
            I,
        _func_cache = nothing,
        analytic = __has_analytic(f1) ? f1.analytic :
            nothing,
        tgrad = __has_tgrad(f1) ? f1.tgrad : nothing,
        jac = __has_jac(f1) ? f1.jac : nothing,
        jac_prototype = __has_jac_prototype(f1) ?
            f1.jac_prototype : nothing,
        sparsity = __has_sparsity(f1) ? f1.sparsity :
            jac_prototype,
        jvp = __has_jvp(f1) ? f1.jvp : nothing,
        vjp = __has_vjp(f1) ? f1.vjp : nothing,
        Wfact = __has_Wfact(f1) ? f1.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f1) ? f1.Wfact_t :
            nothing,
        paramjac = __has_paramjac(f1) ? f1.paramjac :
            nothing,
        observed = __has_observed(f1) ? f1.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f1) ? f1.colorvec :
            nothing,
        sys = __has_sys(f1) ? f1.sys : nothing,
        initialization_data = __has_initialization_data(f1) ? f1.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }


    return if specialize === NoSpecialize
        SplitSDEFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any,
        }(
            f1, f2, g, mass_matrix, _func_cache,
            analytic,
            tgrad, jac, jvp, vjp, jac_prototype,
            sparsity,
            Wfact, Wfact_t, paramjac, observed,
            colorvec, sys, initialization_data
        )
    else
        SplitSDEFunction{
            iip, specialize, typeof(f1), typeof(f2), typeof(g),
            typeof(mass_matrix), typeof(_func_cache),
            typeof(analytic),
            typeof(tgrad), typeof(jac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(colorvec), typeof(sys), typeof(initialization_data),
        }(
            f1, f2, g, mass_matrix, _func_cache, analytic,
            tgrad, jac, jvp, vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac,
            observed, colorvec, sys, initialization_data
        )
    end
end

function SplitSDEFunction(f1, f2, g; kwargs...)
    return SplitSDEFunction{isinplace(f2, 4)}(f1, f2, g; kwargs...)
end
function SplitSDEFunction{iip}(f1, f2, g; kwargs...) where {iip}
    _check_diffusion_iip(g, iip)
    return SplitSDEFunction{iip, DEFAULT_SPECIALIZATION}(
        SDEFunction{iip}(f1, g), SDEFunction{iip}(f2, g),
        g; kwargs...
    )
end
SplitSDEFunction(f::SplitSDEFunction; kwargs...) = f

@add_kwonly function DynamicalSDEFunction(
        f1, f2, g, mass_matrix, _func_cache, analytic, tgrad,
        jac, jvp, vjp,
        jac_prototype, sparsity, Wfact, Wfact_t, paramjac,
        observed, colorvec,
        sys, initialization_data = nothing
    )
    iip = isinplace(f2, 5)
    _check_diffusion_iip(g, iip)
    f1 = f1 isa AbstractSciMLOperator ? f1 : SDEFunction{iip}(f1, g)
    f2 = SDEFunction{iip}(f2, g)

    DynamicalSDEFunction{
        iip, FullSpecialize, typeof(f1), typeof(f2), typeof(g),
        typeof(mass_matrix),
        typeof(_func_cache), typeof(analytic), typeof(tgrad), typeof(jac),
        typeof(jvp), typeof(vjp), typeof(jac_prototype), typeof(sparsity),
        typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
        typeof(colorvec),
        typeof(sys), typeof(initialization_data),
    }(
        f1, f2, g, mass_matrix, _func_cache, analytic, tgrad,
        jac, jvp, vjp, jac_prototype, sparsity, Wfact, Wfact_t, paramjac, observed,
        colorvec, sys, initialization_data
    )
end

function DynamicalSDEFunction{iip, specialize}(
        f1, f2, g;
        mass_matrix = __has_mass_matrix(f1) ?
            f1.mass_matrix : I,
        _func_cache = nothing,
        analytic = __has_analytic(f1) ? f1.analytic :
            nothing,
        tgrad = __has_tgrad(f1) ? f1.tgrad : nothing,
        jac = __has_jac(f1) ? f1.jac : nothing,
        jac_prototype = __has_jac_prototype(f1) ?
            f1.jac_prototype : nothing,
        sparsity = __has_sparsity(f1) ? f1.sparsity :
            jac_prototype,
        jvp = __has_jvp(f1) ? f1.jvp : nothing,
        vjp = __has_vjp(f1) ? f1.vjp : nothing,
        Wfact = __has_Wfact(f1) ? f1.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f1) ? f1.Wfact_t :
            nothing,
        paramjac = __has_paramjac(f1) ? f1.paramjac :
            nothing,
        observed = __has_observed(f1) ? f1.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f1) ? f1.colorvec :
            nothing,
        sys = __has_sys(f1) ? f1.sys : nothing,
        initialization_data = __has_initialization_data(f1) ? f1.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }


    return if specialize === NoSpecialize
        DynamicalSDEFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
        }(
            f1, f2, g, mass_matrix,
            _func_cache,
            analytic, tgrad, jac, jvp, vjp,
            jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, observed,
            colorvec, sys, initialization_data
        )
    else
        DynamicalSDEFunction{
            iip, specialize, typeof(f1), typeof(f2), typeof(g),
            typeof(mass_matrix), typeof(_func_cache),
            typeof(analytic),
            typeof(tgrad), typeof(jac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(colorvec),
            typeof(sys), typeof(initialization_data),
        }(
            f1, f2, g, mass_matrix, _func_cache, analytic,
            tgrad, jac, jvp, vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, observed, colorvec, sys,
            initialization_data
        )
    end
end

function DynamicalSDEFunction(f1, f2, g; kwargs...)
    return DynamicalSDEFunction{isinplace(f2, 5)}(f1, f2, g; kwargs...)
end
function DynamicalSDEFunction{iip}(f1, f2, g; kwargs...) where {iip}
    _check_diffusion_iip(g, iip)
    return DynamicalSDEFunction{iip, DEFAULT_SPECIALIZATION}(
        SDEFunction{iip}(f1, g),
        SDEFunction{iip}(f2, g), g; kwargs...
    )
end
DynamicalSDEFunction(f::DynamicalSDEFunction; kwargs...) = f

function RODEFunction{iip, specialize}(
        f;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        analytic_full = __has_analytic_full(f) ?
            f.analytic_full : false,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    # Setup when the design is finalized by useful integrators

    #=
    jaciip = jac !== nothing ? isinplace(jac,4,"jac",iip) : iip
    tgradiip = tgrad !== nothing ? isinplace(tgrad,4,"tgrad",iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp,5,"jvp",iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp,5,"vjp",iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact,4,"Wfact",iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t,4,"Wfact_t",iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac,4,"paramjac",iip) : iip

    nonconforming = (jaciip,tgradiip,jvpiip,vjpiip,Wfactiip,Wfact_tiip,paramjaciip) .!= iip
    if any(nonconforming)
       nonconforming = findall(nonconforming)
       functions = ["jac","tgrad","jvp","vjp","Wfact","Wfact_t","paramjac"][nonconforming]
       throw(NonconformingFunctionsError(functions))
    end
    =#

    _f = prepare_function(f)


    return if specialize === NoSpecialize
        RODEFunction{
            iip, specialize, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any,
            typeof(_colorvec), Any, Any,
        }(
            _f, mass_matrix, analytic,
            tgrad,
            jac, jvp, vjp,
            jac_prototype,
            sparsity, Wfact, Wfact_t,
            paramjac, observed,
            _colorvec, sys,
            analytic_full, initialization_data
        )
    else
        RODEFunction{
            iip, specialize, typeof(_f), typeof(mass_matrix),
            typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t),
            typeof(paramjac),
            typeof(observed), typeof(_colorvec),
            typeof(sys), typeof(initialization_data),
        }(
            _f, mass_matrix, analytic, tgrad,
            jac, jvp, vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac,
            observed, _colorvec, sys, analytic_full, initialization_data
        )
    end
end

function RODEFunction{iip}(f; kwargs...) where {iip}
    return RODEFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
RODEFunction{iip}(f::RODEFunction; kwargs...) where {iip} = f
function RODEFunction(f; kwargs...)
    return RODEFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f; kwargs...)
end
RODEFunction(f::RODEFunction; kwargs...) = f

function DAEFunction{iip, specialize}(
        f;
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jac_u = __has_jac_u(f) ? f.jac_u : nothing,
        jac_du = __has_jac_du(f) ? f.jac_du : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initializeprob = __has_initializeprob(f) ? f.initializeprob : nothing,
        update_initializeprob! = __has_update_initializeprob!(f) ?
            f.update_initializeprob! : nothing,
        initializeprobmap = __has_initializeprobmap(f) ? f.initializeprobmap : nothing,
        initializeprobpmap = __has_initializeprobpmap(f) ? f.initializeprobpmap : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing,
        nlstep_data = __has_nlstep_data(f) ? f.nlstep_data : nothing
    ) where {
        iip,
        specialize,
    }
    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    jaciip = jac !== nothing ? isinplace(jac, 6, "jac", iip) : iip
    jacuiip = jac_u !== nothing ? isinplace(jac_u, 5, "jac_u", iip) : iip
    jacduiip = jac_du !== nothing ? isinplace(jac_du, 5, "jac_du", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 7, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 7, "vjp", iip) : iip

    nonconforming = (jaciip, jacuiip, jacduiip, jvpiip, vjpiip) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["jac", "jac_u", "jac_du", "jvp", "vjp"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)

    initdata = reconstruct_initialization_data(
        initialization_data, initializeprob, update_initializeprob!,
        initializeprobmap, initializeprobpmap
    )

    return if specialize === NoSpecialize
        DAEFunction{
            iip, specialize, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any,
            Any, typeof(_colorvec), Any, Any, Union{Nothing, ODENLStepData},
        }(
            _f, analytic, tgrad, jac, jac_u, jac_du, jvp,
            vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, observed,
            _colorvec, sys, initdata, nlstep_data
        )
    else
        DAEFunction{
            iip, specialize, typeof(_f), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jac_u), typeof(jac_du),
            typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t),
            typeof(paramjac),
            typeof(observed), typeof(_colorvec),
            typeof(sys), typeof(initdata), typeof(nlstep_data),
        }(
            _f, analytic, tgrad, jac, jac_u, jac_du, jvp, vjp,
            jac_prototype, sparsity, Wfact, Wfact_t,
            paramjac, observed,
            _colorvec, sys, initdata, nlstep_data
        )
    end
end

function DAEFunction{iip}(f; kwargs...) where {iip}
    return DAEFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
DAEFunction{iip}(f::DAEFunction; kwargs...) where {iip} = f
DAEFunction(f; kwargs...) = DAEFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f; kwargs...)
DAEFunction(f::DAEFunction; kwargs...) = f

function DDEFunction{iip, specialize}(
        f;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    jaciip = jac !== nothing ? isinplace(jac, 5, "jac", iip) : iip
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 5, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 6, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 6, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 6, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 6, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 5, "paramjac", iip) : iip

    nonconforming = (
        jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip,
    ) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["jac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t", "paramjac"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)


    return if specialize === NoSpecialize
        DDEFunction{
            iip, specialize, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any,
            Any, typeof(_colorvec), Any, Any,
        }(
            _f, mass_matrix,
            analytic,
            tgrad,
            jac, jvp, vjp,
            jac_prototype,
            sparsity, Wfact,
            Wfact_t,
            paramjac,
            observed,
            _colorvec, sys,
            initialization_data
        )
    else
        DDEFunction{
            iip, specialize, typeof(_f), typeof(mass_matrix), typeof(analytic),
            typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t),
            typeof(paramjac),
            typeof(observed),
            typeof(_colorvec), typeof(sys), typeof(initialization_data),
        }(
            _f, mass_matrix, analytic,
            tgrad, jac, jvp, vjp,
            jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac,
            observed,
            _colorvec, sys, initialization_data
        )
    end
end

function DDEFunction{iip}(f; kwargs...) where {iip}
    return DDEFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
DDEFunction{iip}(f::DDEFunction; kwargs...) where {iip} = f
DDEFunction(f; kwargs...) = DDEFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f; kwargs...)
DDEFunction(f::DDEFunction; kwargs...) = f

@add_kwonly function DynamicalDDEFunction{iip}(
        f1, f2, mass_matrix, analytic, tgrad, jac,
        jvp, vjp,
        jac_prototype, sparsity, Wfact, Wfact_t,
        paramjac,
        observed,
        colorvec, sys, initialization_data = nothing
    ) where {iip}
    f1 = f1 isa AbstractSciMLOperator ? f1 : DDEFunction{iip}(f1)
    f2 = DDEFunction{iip}(f2)

    DynamicalDDEFunction{
        isinplace(f2), FullSpecialize, typeof(f1), typeof(f2),
        typeof(mass_matrix),
        typeof(analytic), typeof(tgrad), typeof(jac), typeof(jvp),
        typeof(vjp),
        typeof(jac_prototype), typeof(sparsity),
        typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
        typeof(colorvec),
        typeof(sys), typeof(initialization_data),
    }(
        f1, f2, mass_matrix, analytic, tgrad, jac, jvp,
        vjp, jac_prototype, sparsity, Wfact, Wfact_t,
        paramjac, observed,
        colorvec, sys, initialization_data
    )
end
function DynamicalDDEFunction{iip, specialize}(
        f1, f2;
        mass_matrix = __has_mass_matrix(f1) ?
            f1.mass_matrix : I,
        analytic = __has_analytic(f1) ? f1.analytic :
            nothing,
        tgrad = __has_tgrad(f1) ? f1.tgrad : nothing,
        jac = __has_jac(f1) ? f1.jac : nothing,
        jvp = __has_jvp(f1) ? f1.jvp : nothing,
        vjp = __has_vjp(f1) ? f1.vjp : nothing,
        jac_prototype = __has_jac_prototype(f1) ?
            f1.jac_prototype : nothing,
        sparsity = __has_sparsity(f1) ? f1.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f1) ? f1.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f1) ? f1.Wfact_t :
            nothing,
        paramjac = __has_paramjac(f1) ? f1.paramjac :
            nothing,
        observed = __has_observed(f1) ? f1.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f1) ? f1.colorvec :
            nothing,
        sys = __has_sys(f1) ? f1.sys : nothing,
        initialization_data = __has_initialization_data(f1) ? f1.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }


    return if specialize === NoSpecialize
        DynamicalDDEFunction{
            iip, specialize, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any, Any,
        }(
            f1, f2, mass_matrix,
            analytic,
            tgrad,
            jac, jvp, vjp,
            jac_prototype,
            sparsity,
            Wfact, Wfact_t,
            paramjac,
            observed, colorvec,
            sys, initialization_data
        )
    else
        DynamicalDDEFunction{
            iip, specialize, typeof(f1), typeof(f2), typeof(mass_matrix),
            typeof(analytic),
            typeof(tgrad), typeof(jac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(colorvec),
            typeof(sys), typeof(initialization_data),
        }(
            f1, f2, mass_matrix, analytic, tgrad, jac, jvp,
            vjp, jac_prototype, sparsity,
            Wfact, Wfact_t, paramjac, observed,
            colorvec, sys, initialization_data
        )
    end
end

function DynamicalDDEFunction(f1, f2 = nothing; kwargs...)
    return DynamicalDDEFunction{isinplace(f1, 6)}(f1, f2; kwargs...)
end
function DynamicalDDEFunction{iip}(f1, f2; kwargs...) where {iip}
    return DynamicalDDEFunction{iip, DEFAULT_SPECIALIZATION}(
        DDEFunction{iip}(f1),
        DDEFunction{iip}(f2); kwargs...
    )
end
DynamicalDDEFunction(f::DynamicalDDEFunction; kwargs...) = f

function SDDEFunction{iip, specialize}(
        f, g;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        ggprime = nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    _f = prepare_function(f)
    _g = prepare_function(g)


    return if specialize === NoSpecialize
        SDDEFunction{
            iip, specialize, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any,
            Any, Any,
            Any, typeof(_colorvec), Any, Any,
        }(
            _f, _g, mass_matrix,
            analytic, tgrad,
            jac,
            jvp,
            vjp,
            jac_prototype,
            sparsity, Wfact,
            Wfact_t,
            paramjac, ggprime,
            observed,
            _colorvec,
            sys, initialization_data
        )
    else
        SDDEFunction{
            iip, specialize, typeof(_f), typeof(_g),
            typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t),
            typeof(paramjac), typeof(ggprime), typeof(observed),
            typeof(_colorvec), typeof(sys), typeof(initialization_data),
        }(
            _f, _g, mass_matrix,
            analytic, tgrad, jac,
            jvp, vjp, jac_prototype,
            sparsity, Wfact,
            Wfact_t,
            paramjac, ggprime,
            observed, _colorvec, sys,
            initialization_data
        )
    end
end

function SDDEFunction{iip}(f, g; kwargs...) where {iip}
    return SDDEFunction{iip, DEFAULT_SPECIALIZATION}(f, g; kwargs...)
end
SDDEFunction{iip}(f::SDDEFunction, g; kwargs...) where {iip} = f
function SDDEFunction(f, g; kwargs...)
    return SDDEFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f, g; kwargs...)
end
SDDEFunction(f::SDDEFunction; kwargs...) = f

function NonlinearFunction{iip, specialize}(
        f;
        mass_matrix = __has_mass_matrix(f) ?
            f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic :
            nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype : nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t :
            nothing,
        paramjac = __has_paramjac(f) ? f.paramjac :
            nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED_NO_TIME,
        colorvec = __has_colorvec(f) ? f.colorvec :
            nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        resid_prototype = __has_resid_prototype(f) ? f.resid_prototype : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing,
        lambda_extended = false
    ) where {
        iip, specialize,
    }
    if mass_matrix === I && f isa Tuple
        mass_matrix = ((I for i in 1:length(f))...,)
    end

    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = update_coefficients! #(J,u,p,t)
        else
            jac = (u, p, t) -> update_coefficients!(deepcopy(jac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    # `lambda_extended` shifts every derivative-function arity by one for the trailing
    # continuation parameter λ of `HomotopyProblem`: `jac(J, u, p, λ)` / `jac(u, p, λ)`.
    argshift = lambda_extended ? 1 : 0
    jaciip = jac !== nothing ? isinplace(jac, 3 + argshift, "jac", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 4 + argshift, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 4 + argshift, "vjp", iip) : iip

    nonconforming = (jaciip, jvpiip, vjpiip) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["jac", "jvp", "vjp"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)

    return if specialize === NoSpecialize
        NonlinearFunction{
            iip, specialize,
            Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any,
            Any, Any, Any,
            typeof(_colorvec), Any, Any, Any,
        }(
            _f, mass_matrix,
            analytic, tgrad, jac,
            jvp, vjp,
            jac_prototype,
            sparsity, Wfact,
            Wfact_t, paramjac,
            observed,
            _colorvec, sys, resid_prototype, initialization_data
        )
    else
        NonlinearFunction{
            iip, specialize,
            typeof(_f), typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(sparsity), typeof(Wfact),
            typeof(Wfact_t), typeof(paramjac),
            typeof(observed),
            typeof(_colorvec), typeof(sys), typeof(resid_prototype),
            typeof(initialization_data),
        }(
            _f, mass_matrix,
            analytic, tgrad, jac,
            jvp, vjp, jac_prototype, sparsity,
            Wfact,
            Wfact_t, paramjac,
            observed, _colorvec, sys, resid_prototype, initialization_data
        )
    end
end

function NonlinearFunction{iip}(f; kwargs...) where {iip}
    return NonlinearFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
NonlinearFunction{iip}(f::NonlinearFunction; kwargs...) where {iip} = f
function NonlinearFunction(f; lambda_extended = false, kwargs...)
    iip = isinplace(f, lambda_extended ? 4 : 3)
    return NonlinearFunction{iip, DEFAULT_SPECIALIZATION}(
        f; lambda_extended, kwargs...
    )
end
NonlinearFunction(f::NonlinearFunction; kwargs...) = f

function HomotopyNonlinearFunction{iip, specialize}(
        f;
        polynomialize = __has_polynomialize(f) ? f.polynomialize : DEFAULT_POLYNOMIALIZE,
        unpolynomialize = __has_unpolynomialize(f) ? f.unpolynomialize :
            DEFAULT_UNPOLYNOMIALIZE,
        denominator = __has_denominator(f) ? f.denominator : Returns(()),
        kwargs...
    ) where {iip, specialize}
    f = f isa NonlinearFunction ? f : NonlinearFunction{iip, specialize}(f; kwargs...)

    return if specialize === NoSpecialize
        HomotopyNonlinearFunction{iip, specialize, Any, Any, Any, Any}(
            f, polynomialize, unpolynomialize, denominator
        )
    else
        HomotopyNonlinearFunction{
            iip, specialize, typeof(f), typeof(polynomialize),
            typeof(unpolynomialize), typeof(denominator),
        }(
            f, polynomialize, unpolynomialize, denominator
        )
    end
end

function HomotopyNonlinearFunction{iip}(f; kwargs...) where {iip}
    return HomotopyNonlinearFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
HomotopyNonlinearFunction{iip}(f::HomotopyNonlinearFunction; kwargs...) where {iip} = f
function HomotopyNonlinearFunction(f; kwargs...)
    return HomotopyNonlinearFunction{isinplace(f, 3), DEFAULT_SPECIALIZATION}(f; kwargs...)
end
HomotopyNonlinearFunction(f::HomotopyNonlinearFunction; kwargs...) = f

function IntervalNonlinearFunction{iip, specialize}(
        f;
        analytic = __has_analytic(f) ?
            f.analytic :
            nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        observed = __has_observed(f) ?
            f.observed :
            DEFAULT_OBSERVED_NO_TIME,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {
        iip,
        specialize,
    }
    jaciip = jac !== nothing ? isinplace(jac, 3, "jac", iip) : iip
    jaciip == iip || throw(NonconformingFunctionsError(["jac"]))

    _f = prepare_function(f)

    return if specialize === NoSpecialize
        IntervalNonlinearFunction{
            iip, specialize,
            Any, Any, Any, Any, Any, Any,
        }(
            _f, analytic, jac, observed, sys, initialization_data
        )
    else
        IntervalNonlinearFunction{
            iip, specialize,
            typeof(_f), typeof(analytic), typeof(jac),
            typeof(observed),
            typeof(sys), typeof(initialization_data),
        }(
            _f, analytic, jac,
            observed, sys, initialization_data
        )
    end
end

function IntervalNonlinearFunction{iip}(f; kwargs...) where {iip}
    return IntervalNonlinearFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
IntervalNonlinearFunction{iip}(f::IntervalNonlinearFunction; kwargs...) where {iip} = f
function IntervalNonlinearFunction(f; kwargs...)
    return IntervalNonlinearFunction{isinplace(f, 3), DEFAULT_SPECIALIZATION}(f; kwargs...)
end
IntervalNonlinearFunction(f::IntervalNonlinearFunction; kwargs...) = f

"""
$(TYPEDEF)

An `ADTypes.AbstractADType` marker indicating that no automatic differentiation backend
has been selected. It is the default `adtype` of an `OptimizationFunction` constructed
without specifying a backend, signaling that derivatives must be supplied manually or
chosen by the solver rather than generated via automatic differentiation.
"""
struct NoAD <: AbstractADType end

(f::OptimizationFunction)(args...) = invoke_with_despecialized_parameters(f.f, args)
function OptimizationFunction(f, args...; kwargs...)
    isinplace(f, 2, outofplace_param_number = 2)
    return OptimizationFunction{true}(f, args...; kwargs...)
end

function OptimizationFunction{iip}(
        f, adtype::AbstractADType = NoAD(); kwargs...
    ) where {iip}
    return OptimizationFunction{iip, FullSpecialize}(f, adtype; kwargs...)
end

# `remake` and `ConstructionBase` rebuild through `T{iip, specialization(f)}(f; props...)`,
# which passes `adtype` as a keyword.
function OptimizationFunction{iip, specialize}(
        f; adtype::AbstractADType = NoAD(), kwargs...
    ) where {iip, specialize <: AbstractSpecialization}
    return OptimizationFunction{iip, specialize}(f, adtype; kwargs...)
end

# Before the specialization marker existed, the second type parameter was the AD type
# and this spelling rebuilt a function from its properties.
function OptimizationFunction{iip, AD}(
        f; adtype::AD, kwargs...
    ) where {iip, AD <: AbstractADType}
    return OptimizationFunction{iip}(f, adtype; kwargs...)
end

function OptimizationFunction{iip, specialize}(
        f, adtype::AbstractADType;
        grad = nothing, fg = nothing, hess = nothing, hv = nothing, fgh = nothing,
        cons = nothing, cons_j = nothing, cons_jvp = nothing,
        cons_vjp = nothing, cons_h = nothing,
        hess_prototype = nothing,
        cons_jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype : nothing,
        cons_hess_prototype = nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED_NO_TIME,
        expr = nothing, cons_expr = nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        lag_h = nothing, lag_hess_prototype = nothing,
        hess_colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        cons_jac_colorvec = __has_colorvec(f) ? f.colorvec :
            nothing,
        cons_hess_colorvec = __has_colorvec(f) ? f.colorvec :
            nothing,
        lag_hess_colorvec = nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {iip, specialize <: AbstractSpecialization}

    return OptimizationFunction{
        iip, typeof(adtype), typeof(f), typeof(grad), typeof(fg), typeof(hess),
        typeof(fgh), typeof(hv),
        typeof(cons), typeof(cons_j), typeof(cons_jvp),
        typeof(cons_vjp), typeof(cons_h),
        typeof(hess_prototype),
        typeof(cons_jac_prototype), typeof(cons_hess_prototype),
        typeof(observed),
        typeof(expr), typeof(cons_expr), typeof(sys), typeof(lag_h),
        typeof(lag_hess_prototype), typeof(hess_colorvec),
        typeof(cons_jac_colorvec), typeof(cons_hess_colorvec),
        typeof(lag_hess_colorvec), typeof(initialization_data), specialize,
    }(
        f, adtype, grad, fg, hess, fgh,
        hv, cons, cons_j, cons_jvp,
        cons_vjp, cons_h,
        hess_prototype, cons_jac_prototype,
        cons_hess_prototype, observed, expr, cons_expr, sys,
        lag_h, lag_hess_prototype, hess_colorvec, cons_jac_colorvec,
        cons_hess_colorvec, lag_hess_colorvec, initialization_data
    )
end

# Function call operator for MultiObjectiveOptimizationFunction
(f::MultiObjectiveOptimizationFunction)(args...) =
    invoke_with_despecialized_parameters(f.f, args)

# Convenience constructor
function MultiObjectiveOptimizationFunction(f, args...; kwargs...)
    isinplace(f, 3)
    return MultiObjectiveOptimizationFunction{true}(f, args...; kwargs...)
end

# Constructor with keyword arguments
function MultiObjectiveOptimizationFunction{iip}(
        f, adtype::AbstractADType = NoAD();
        jac = nothing, hess = Vector{Nothing}(undef, 0), hv = nothing,
        cons = nothing, cons_j = nothing, cons_jvp = nothing,
        cons_vjp = nothing, cons_h = nothing,
        hess_prototype = nothing,
        cons_jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype : nothing,
        cons_hess_prototype = nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED_NO_TIME,
        expr = nothing, cons_expr = nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        lag_h = nothing, lag_hess_prototype = nothing,
        hess_colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        cons_jac_colorvec = __has_colorvec(f) ? f.colorvec :
            nothing,
        cons_hess_colorvec = __has_colorvec(f) ? f.colorvec :
            nothing,
        lag_hess_colorvec = nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {iip}
    isinplace(f, 2; has_two_dispatches = false, isoptimization = true)

    return MultiObjectiveOptimizationFunction{
        iip, typeof(adtype), typeof(f), typeof(jac), typeof(hess),
        typeof(hv),
        typeof(cons), typeof(cons_j), typeof(cons_jvp),
        typeof(cons_vjp), typeof(cons_h),
        typeof(hess_prototype),
        typeof(cons_jac_prototype), typeof(cons_hess_prototype),
        typeof(observed),
        typeof(expr), typeof(cons_expr), typeof(sys), typeof(lag_h),
        typeof(lag_hess_prototype), typeof(hess_colorvec),
        typeof(cons_jac_colorvec), typeof(cons_hess_colorvec),
        typeof(lag_hess_colorvec), typeof(initialization_data),
    }(
        f, adtype, jac, hess,
        hv, cons, cons_j, cons_jvp,
        cons_vjp, cons_h,
        hess_prototype, cons_jac_prototype,
        cons_hess_prototype, observed, expr, cons_expr, sys,
        lag_h, lag_hess_prototype, hess_colorvec, cons_jac_colorvec,
        cons_hess_colorvec, lag_hess_colorvec, initialization_data
    )
end

function BVPFunction{iip, specialize, twopoint}(
        f, bc;
        cost = __has_cost(f) ? f.cost : nothing,
        equality = __has_equality(f) ? f.equality : nothing,
        inequality = __has_inequality(f) ? f.inequality : nothing,
        f_prototype = __has_f_prototype(f) ? f.f_prototype : nothing,
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        bcjac = __has_jac(bc) ? bc.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
        bcjac_prototype = __has_jac_prototype(bc) ? bc.jac_prototype : nothing,
        bcresid_prototype = nothing,
        sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed : DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        bccolorvec = __has_colorvec(bc) ? bc.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {iip, specialize, twopoint}
    if mass_matrix === I && f isa Tuple
        mass_matrix = ((I for i in 1:length(f))...,)
    end

    if (specialize === FunctionWrapperSpecialize) &&
            !(f isa FunctionWrappersWrappers.FunctionWrappersWrapper)
        error("FunctionWrapperSpecialize must be used on the problem constructor for access to u0, p, and t types!")
    end

    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip_f
            jac = update_coefficients! #(J,u,p,t)
        else
            jac_prototype_copy = deepcopy(jac_prototype)
            jac = (u, p, t) -> update_coefficients!(jac_prototype_copy, u, p, t)
        end
    end

    if bcjac === nothing && isa(bcjac_prototype, AbstractSciMLOperator)
        if iip_bc
            bcjac = update_coefficients! #(J,u,p,t)
        else
            bcjac_prototype_copy = deepcopy(bcjac_prototype)
            bcjac = (u, p, t) -> update_coefficients!(bcjac_prototype_copy, u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    if bcjac_prototype !== nothing && bccolorvec === nothing &&
            ArrayInterface.fast_matrix_colors(bcjac_prototype)
        _bccolorvec = ArrayInterface.matrix_colors(bcjac_prototype)
    else
        _bccolorvec = bccolorvec
    end

    bciip = if !twopoint
        try
            isinplace(bc, 4, "bc", iip)
        catch e
            isinplace(bc, 5, "bc", iip)
        end
    else
        @assert length(bc) == 2
        bc = Tuple(bc)
        if isinplace(first(bc), 3, "bc", iip) != isinplace(last(bc), 3, "bc", iip)
            throw(NonconformingFunctionsError(["bc[1]", "bc[2]"]))
        end
        isinplace(first(bc), 3, "bc", iip)
    end
    jaciip = jac !== nothing ? isinplace(jac, 4, "jac", iip) : iip
    bcjaciip = if bcjac !== nothing
        if !twopoint
            isinplace(bcjac, 4, "bcjac", bciip)
        else
            @assert length(bcjac) == 2
            bcjac = Tuple(bcjac)
            if isinplace(first(bcjac), 3, "bcjac", bciip) !=
                    isinplace(last(bcjac), 3, "bcjac", bciip)
                throw(NonconformingFunctionsError(["bcjac[1]", "bcjac[2]"]))
            end
            isinplace(bcjac, 3, "bcjac", iip)
        end
    else
        bciip
    end
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 4, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 5, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 5, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 5, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 5, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 4, "paramjac", iip) : iip
    costiip = cost !== nothing ? isinplace(cost, 2, "cost", iip) : iip
    equalityiip = equality !== nothing ? isinplace(equality, 3, "equality", iip) : iip
    inequalityiip = inequality !== nothing ? isinplace(inequality, 3, "inequality", iip) :
        iip

    nonconforming = (
        bciip, jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip, costiip, equalityiip, inequalityiip,
    ) .!= iip
    bc_nonconforming = bcjaciip .!= bciip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = [
            "bc", "jac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t",
            "paramjac", "cost", "equality", "inequality",
        ][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    if twopoint
        if iip && (bcresid_prototype === nothing || length(bcresid_prototype) != 2)
            error("bcresid_prototype must be a tuple / indexable collection of length 2 for a inplace TwoPointBVPFunction")
        end
        if bcresid_prototype !== nothing && length(bcresid_prototype) == 2
            bcresid_prototype = ArrayPartition(
                first(bcresid_prototype),
                last(bcresid_prototype)
            )
        end

        bccolorvec !== nothing && length(bccolorvec) == 2 &&
            (bccolorvec = Tuple(bccolorvec))

        bcjac_prototype !== nothing && length(bcjac_prototype) == 2 &&
            (bcjac_prototype = Tuple(bcjac_prototype))
    end

    if any(bc_nonconforming)
        bc_nonconforming = findall(bc_nonconforming)
        functions = ["bcjac"][bc_nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)


    return if specialize === NoSpecialize
        BVPFunction{
            iip, specialize, twopoint, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any,
            Any, typeof(_colorvec), typeof(_bccolorvec), Any, Any,
        }(
            _f, bc, cost, equality, inequality, f_prototype, mass_matrix,
            analytic, tgrad, jac, bcjac, jvp, vjp, jac_prototype,
            bcjac_prototype, bcresid_prototype,
            sparsity, Wfact, Wfact_t, paramjac, observed,
            _colorvec, _bccolorvec, sys, initialization_data
        )
    else
        BVPFunction{
            iip, specialize, twopoint, typeof(_f), typeof(bc), typeof(cost),
            typeof(equality), typeof(inequality), typeof(f_prototype),
            typeof(mass_matrix), typeof(analytic), typeof(tgrad), typeof(jac),
            typeof(bcjac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(bcjac_prototype), typeof(bcresid_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(_colorvec), typeof(_bccolorvec), typeof(sys),
            typeof(initialization_data),
        }(
            _f, bc, cost, equality, inequality, f_prototype, mass_matrix, analytic,
            tgrad, jac, bcjac, jvp, vjp,
            jac_prototype, bcjac_prototype, bcresid_prototype, sparsity,
            Wfact, Wfact_t, paramjac,
            observed,
            _colorvec, _bccolorvec, sys, initialization_data
        )
    end
end

function BVPFunction{iip}(
        f, bc; twopoint::Union{Val, Bool} = Val(false),
        kwargs...
    ) where {iip}
    return BVPFunction{iip, DEFAULT_SPECIALIZATION, _unwrap_val(twopoint)}(f, bc; kwargs...)
end
BVPFunction{iip}(f::BVPFunction, bc; kwargs...) where {iip} = f
function BVPFunction(f, bc; twopoint::Union{Val, Bool} = Val(false), kwargs...)
    return BVPFunction{isinplace(f, 4), DEFAULT_SPECIALIZATION, _unwrap_val(twopoint)}(f, bc; kwargs...)
end
BVPFunction(f::BVPFunction; kwargs...) = f

function DynamicalBVPFunction{iip, specialize, twopoint}(
        f, bc;
        cost = __has_cost(f) ? f.cost : nothing,
        equality = __has_equality(f) ? f.equality : nothing,
        inequality = __has_inequality(f) ? f.inequality : nothing,
        f_prototype = __has_f_prototype(f) ? f.f_prototype : nothing,
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix : I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        bcjac = __has_jac(bc) ? bc.jac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ? f.jac_prototype : nothing,
        bcjac_prototype = __has_jac_prototype(bc) ? bc.jac_prototype : nothing,
        bcresid_prototype = nothing,
        sparsity = __has_sparsity(f) ? f.sparsity : jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed : DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        bccolorvec = __has_colorvec(bc) ? bc.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing
    ) where {iip, specialize, twopoint}
    if mass_matrix === I && f isa Tuple
        mass_matrix = ((I for i in 1:length(f))...,)
    end

    if (specialize === FunctionWrapperSpecialize) &&
            !(f isa FunctionWrappersWrappers.FunctionWrappersWrapper)
        error("FunctionWrapperSpecialize must be used on the problem constructor for access to u0, p, and t types!")
    end

    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip_f
            jac = update_coefficients! #(J,u,p,t)
        else
            jac_prototype_copy = deepcopy(jac_prototype)
            jac = (u, p, t) -> update_coefficients!(jac_prototype_copy, u, p, t)
        end
    end

    if bcjac === nothing && isa(bcjac_prototype, AbstractSciMLOperator)
        if iip_bc
            bcjac = update_coefficients! #(J,u,p,t)
        else
            bcjac_prototype_copy = deepcopy(jac_prototype)
            bcjac = (u, p, t) -> update_coefficients!(bcjac_prototype_copy, u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    if bcjac_prototype !== nothing && bccolorvec === nothing &&
            ArrayInterface.fast_matrix_colors(bcjac_prototype)
        _bccolorvec = ArrayInterface.matrix_colors(bcjac_prototype)
    else
        _bccolorvec = bccolorvec
    end

    bciip = if !twopoint
        isinplace(bc, 5, "bc", iip)
    else
        @assert length(bc) == 2
        bc = Tuple(bc)
        if isinplace(first(bc), 4, "bc", iip) != isinplace(last(bc), 4, "bc", iip)
            throw(NonconformingFunctionsError(["bc[1]", "bc[2]"]))
        end
        isinplace(first(bc), 4, "bc", iip)
    end
    jaciip = jac !== nothing ? isinplace(jac, 5, "jac", iip) : iip
    bcjaciip = if bcjac !== nothing
        if !twopoint
            isinplace(bcjac, 5, "bcjac", bciip)
        else
            @assert length(bcjac) == 2
            bcjac = Tuple(bcjac)
            if isinplace(first(bcjac), 4, "bcjac", bciip) !=
                    isinplace(last(bcjac), 4, "bcjac", bciip)
                throw(NonconformingFunctionsError(["bcjac[1]", "bcjac[2]"]))
            end
            isinplace(bcjac, 4, "bcjac", iip)
        end
    else
        bciip
    end
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 5, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 6, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 6, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 6, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 6, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 5, "paramjac", iip) : iip
    costiip = cost !== nothing ? isinplace(cost, 3, "cost", iip) : iip
    equalityiip = equality !== nothing ? isinplace(equality, 4, "equality", iip) : iip
    inequalityiip = inequality !== nothing ? isinplace(inequality, 4, "inequality", iip) :
        iip

    nonconforming = (
        bciip, jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip, costiip, equalityiip, inequalityiip,
    ) .!= iip
    bc_nonconforming = bcjaciip .!= bciip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = [
            "bc", "jac", "bcjac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t",
            "paramjac", "cost", "equality", "inequality",
        ][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    if twopoint
        if iip && (bcresid_prototype === nothing || length(bcresid_prototype) != 2)
            error("bcresid_prototype must be a tuple / indexable collection of length 2 for a inplace TwoPointBVPFunction")
        end
        if bcresid_prototype !== nothing && length(bcresid_prototype) == 2
            bcresid_prototype = ArrayPartition(
                first(bcresid_prototype),
                last(bcresid_prototype)
            )
        end

        bccolorvec !== nothing && length(bccolorvec) == 2 &&
            (bccolorvec = Tuple(bccolorvec))

        bcjac_prototype !== nothing && length(bcjac_prototype) == 2 &&
            (bcjac_prototype = Tuple(bcjac_prototype))
    end

    if any(bc_nonconforming)
        bc_nonconforming = findall(bc_nonconforming)
        functions = ["bcjac"][bc_nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)


    return if specialize === NoSpecialize
        DynamicalBVPFunction{
            iip, specialize, twopoint, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
            Any,
            Any, typeof(_colorvec), typeof(_bccolorvec), Any, Any,
        }(
            _f, bc, cost, equality, inequality, f_prototype, mass_matrix,
            analytic, tgrad, jac, bcjac, jvp, vjp, jac_prototype,
            bcjac_prototype, bcresid_prototype,
            sparsity, Wfact, Wfact_t, paramjac, observed,
            _colorvec, _bccolorvec, sys, initialization_data
        )
    else
        DynamicalBVPFunction{
            iip, specialize, twopoint, typeof(_f), typeof(bc), typeof(cost),
            typeof(equality), typeof(inequality), typeof(f_prototype),
            typeof(mass_matrix), typeof(analytic), typeof(tgrad), typeof(jac),
            typeof(bcjac), typeof(jvp), typeof(vjp), typeof(jac_prototype),
            typeof(bcjac_prototype), typeof(bcresid_prototype), typeof(sparsity),
            typeof(Wfact), typeof(Wfact_t), typeof(paramjac), typeof(observed),
            typeof(_colorvec), typeof(_bccolorvec), typeof(sys),
            typeof(initialization_data),
        }(
            _f, bc, cost, equality, inequality, f_prototype, mass_matrix, analytic,
            tgrad, jac, bcjac, jvp, vjp,
            jac_prototype, bcjac_prototype, bcresid_prototype, sparsity,
            Wfact, Wfact_t, paramjac,
            observed,
            _colorvec, _bccolorvec, sys, initialization_data
        )
    end
end

function DynamicalBVPFunction{iip}(
        f, bc; twopoint::Union{Val, Bool} = Val(false),
        kwargs...
    ) where {iip}
    return DynamicalBVPFunction{iip, DEFAULT_SPECIALIZATION, _unwrap_val(twopoint)}(f, bc; kwargs...)
end
DynamicalBVPFunction{iip}(f::DynamicalBVPFunction, bc; kwargs...) where {iip} = f
function DynamicalBVPFunction(f, bc; twopoint::Union{Val, Bool} = Val(false), kwargs...)
    return DynamicalBVPFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION, _unwrap_val(twopoint)}(
        f, bc; kwargs...
    )
end
DynamicalBVPFunction(f::DynamicalBVPFunction; kwargs...) = f

function IntegralFunction{iip, specialize}(f, integrand_prototype) where {iip, specialize}
    _f = prepare_function(f)
    return IntegralFunction{iip, specialize, typeof(_f), typeof(integrand_prototype)}(
        _f,
        integrand_prototype
    )
end

function IntegralFunction{iip}(f, integrand_prototype) where {iip}
    return IntegralFunction{iip, DEFAULT_SPECIALIZATION}(f, integrand_prototype)
end
function IntegralFunction(f)
    calculated_iip = isinplace(f, 3, "integral", true)
    if calculated_iip
        throw(IntegrandMismatchFunctionError(calculated_iip, false))
    end
    return IntegralFunction{false}(f, nothing)
end
function IntegralFunction(f, integrand_prototype)
    calculated_iip = isinplace(f, 3, "integral", true)
    return IntegralFunction{calculated_iip}(f, integrand_prototype)
end

function BatchIntegralFunction{iip, specialize}(
        f, integrand_prototype;
        max_batch::Integer = typemax(Int)
    ) where {iip, specialize}
    _f = prepare_function(f)
    return BatchIntegralFunction{
        iip,
        specialize,
        typeof(_f),
        typeof(integrand_prototype),
    }(
        _f,
        integrand_prototype,
        max_batch
    )
end

function BatchIntegralFunction{iip}(
        f,
        integrand_prototype;
        kwargs...
    ) where {iip}
    return BatchIntegralFunction{iip, DEFAULT_SPECIALIZATION}(
        f,
        integrand_prototype;
        kwargs...
    )
end

function BatchIntegralFunction(f; kwargs...)
    calculated_iip = isinplace(f, 3, "batchintegral", true)
    if calculated_iip
        throw(IntegrandMismatchFunctionError(calculated_iip, false))
    end
    return BatchIntegralFunction{false}(f, nothing; kwargs...)
end
function BatchIntegralFunction(f, integrand_prototype; kwargs...)
    calculated_iip = isinplace(f, 3, "batchintegral", true)
    return BatchIntegralFunction{calculated_iip}(f, integrand_prototype; kwargs...)
end

function ODEInputFunction{iip, specialize}(
        f;
        mass_matrix = __has_mass_matrix(f) ? f.mass_matrix :
            I,
        analytic = __has_analytic(f) ? f.analytic : nothing,
        tgrad = __has_tgrad(f) ? f.tgrad : nothing,
        jac = __has_jac(f) ? f.jac : nothing,
        controljac = __has_controljac(f) ? f.controljac : nothing,
        jvp = __has_jvp(f) ? f.jvp : nothing,
        vjp = __has_vjp(f) ? f.vjp : nothing,
        jac_prototype = __has_jac_prototype(f) ?
            f.jac_prototype :
            nothing,
        controljac_prototype = __has_controljac_prototype(f) ?
            f.controljac_prototype :
            nothing,
        sparsity = __has_sparsity(f) ? f.sparsity :
            jac_prototype,
        Wfact = __has_Wfact(f) ? f.Wfact : nothing,
        Wfact_t = __has_Wfact_t(f) ? f.Wfact_t : nothing,
        W_prototype = __has_W_prototype(f) ? f.W_prototype : nothing,
        paramjac = __has_paramjac(f) ? f.paramjac : nothing,
        observed = __has_observed(f) ? f.observed :
            DEFAULT_OBSERVED,
        colorvec = __has_colorvec(f) ? f.colorvec : nothing,
        sys = __has_sys(f) ? f.sys : nothing,
        initializeprob = __has_initializeprob(f) ? f.initializeprob : nothing,
        update_initializeprob! = __has_update_initializeprob!(f) ?
            f.update_initializeprob! : nothing,
        initializeprobmap = __has_initializeprobmap(f) ? f.initializeprobmap : nothing,
        initializeprobpmap = __has_initializeprobpmap(f) ? f.initializeprobpmap : nothing,
        initialization_data = __has_initialization_data(f) ? f.initialization_data :
            nothing,
        nlstep_data = __has_nlstep_data(f) ? f.nlstep_data : nothing
    ) where {
        iip,
        specialize,
    }
    if mass_matrix === I && f isa Tuple
        mass_matrix = ((I for i in 1:length(f))...,)
    end

    if (specialize === FunctionWrapperSpecialize) &&
            !(f isa FunctionWrappersWrappers.FunctionWrappersWrapper)
        error("FunctionWrapperSpecialize must be used on the problem constructor for access to u0, p, and t types!")
    end

    if jac === nothing && isa(jac_prototype, AbstractSciMLOperator)
        if iip
            jac = (J, x, u, p, t) -> update_coefficients!(J, x, p, t) #(J,x,u,p,t)
        else
            jac = (x, u, p, t) -> update_coefficients(deepcopy(jac_prototype), x, p, t)
        end
    end

    if controljac === nothing && isa(controljac_prototype, AbstractSciMLOperator)
        if iip_bc
            controljac = (J, x, u, p, t) -> update_coefficients!(J, u, p, t) #(J,x,u,p,t)
        else
            controljac = (
                x, u, p, t,
            ) -> update_coefficients(deepcopy(controljac_prototype), u, p, t)
        end
    end

    if jac_prototype !== nothing && colorvec === nothing &&
            ArrayInterface.fast_matrix_colors(jac_prototype)
        _colorvec = ArrayInterface.matrix_colors(jac_prototype)
    else
        _colorvec = colorvec
    end

    jaciip = jac !== nothing ? isinplace(jac, 5, "jac", iip) : iip
    controljaciip = controljac !== nothing ? isinplace(controljac, 5, "controljac", iip) :
        iip
    tgradiip = tgrad !== nothing ? isinplace(tgrad, 5, "tgrad", iip) : iip
    jvpiip = jvp !== nothing ? isinplace(jvp, 6, "jvp", iip) : iip
    vjpiip = vjp !== nothing ? isinplace(vjp, 6, "vjp", iip) : iip
    Wfactiip = Wfact !== nothing ? isinplace(Wfact, 6, "Wfact", iip) : iip
    Wfact_tiip = Wfact_t !== nothing ? isinplace(Wfact_t, 6, "Wfact_t", iip) : iip
    paramjaciip = paramjac !== nothing ? isinplace(paramjac, 5, "paramjac", iip) : iip

    nonconforming = (
        jaciip, tgradiip, jvpiip, vjpiip, Wfactiip, Wfact_tiip,
        paramjaciip,
    ) .!= iip
    if any(nonconforming)
        nonconforming = findall(nonconforming)
        functions = ["jac", "tgrad", "jvp", "vjp", "Wfact", "Wfact_t", "paramjac"][nonconforming]
        throw(NonconformingFunctionsError(functions))
    end

    _f = prepare_function(f)


    initdata = reconstruct_initialization_data(
        initialization_data, initializeprob, update_initializeprob!,
        initializeprobmap, initializeprobpmap
    )

    return if specialize === NoSpecialize
        ODEInputFunction{
            iip, specialize,
            Any, Any, Any, Any,
            Any, Any, Any, Any, typeof(jac_prototype), typeof(controljac_prototype),
            typeof(sparsity), Any, Any, typeof(W_prototype), Any,
            Any,
            typeof(_colorvec),
            typeof(sys), Union{Nothing, OverrideInitData},
        }(
            _f, mass_matrix, analytic, tgrad, jac, controljac,
            jvp, vjp, jac_prototype, controljac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac,
            observed, _colorvec, sys, initdata
        )
    elseif specialize === false
        ODEInputFunction{
            iip, FunctionWrapperSpecialize,
            typeof(_f), typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(controljac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(controljac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t), typeof(W_prototype),
            typeof(paramjac),
            typeof(observed),
            typeof(_colorvec),
            typeof(sys), typeof(initdata),
        }(
            _f, mass_matrix,
            analytic, tgrad, jac, controljac,
            jvp, vjp, jac_prototype, controljac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac,
            observed, _colorvec, sys, initdata
        )
    else
        ODEInputFunction{
            iip, specialize,
            typeof(_f), typeof(mass_matrix), typeof(analytic), typeof(tgrad),
            typeof(jac), typeof(controljac), typeof(jvp), typeof(vjp),
            typeof(jac_prototype), typeof(controljac_prototype),
            typeof(sparsity), typeof(Wfact), typeof(Wfact_t), typeof(W_prototype),
            typeof(paramjac),
            typeof(observed),
            typeof(_colorvec),
            typeof(sys), typeof(initdata),
        }(
            _f, mass_matrix, analytic, tgrad,
            jac, controljac, jvp, vjp, jac_prototype, controljac_prototype, sparsity, Wfact,
            Wfact_t, W_prototype, paramjac,
            observed, _colorvec, sys, initdata
        )
    end
end

function ODEInputFunction{iip}(f; kwargs...) where {iip}
    return ODEInputFunction{iip, DEFAULT_SPECIALIZATION}(f; kwargs...)
end
ODEInputFunction{iip}(f::ODEInputFunction; kwargs...) where {iip} = f
function ODEInputFunction(f; kwargs...)
    return ODEInputFunction{isinplace(f, 5), DEFAULT_SPECIALIZATION}(f; kwargs...)
end
ODEInputFunction(f::ODEInputFunction; kwargs...) = f

########## Utility functions


function reconstruct_initialization_data(
        initdata, initprob, update_initprob!, initprobmap, initprobpmap;
        is_update_oop = Val(false), initializeprob_du0map = nothing
    )
    if initdata === nothing && initprob !== nothing
        initdata = OverrideInitData(
            initprob, update_initprob!, initprobmap, initprobpmap;
            is_update_oop, initializeprob_du0map
        )
    end
    return initdata
end

########## Existence Functions

# Check that field/property exists (may be nothing)
__has_jac(f) = hasfield(typeof(f), :jac)
__has_jac_u(f) = hasfield(typeof(f), :jac_u)
__has_jac_du(f) = hasfield(typeof(f), :jac_du)
__has_jvp(f) = hasfield(typeof(f), :jvp)
__has_vjp(f) = hasfield(typeof(f), :vjp)
__has_tgrad(f) = hasfield(typeof(f), :tgrad)
__has_Wfact(f) = hasfield(typeof(f), :Wfact)
__has_Wfact_t(f) = hasfield(typeof(f), :Wfact_t)
__has_W_prototype(f) = hasfield(typeof(f), :W_prototype)
__has_paramjac(f) = hasfield(typeof(f), :paramjac)
__has_vjp_p(f) = hasfield(typeof(f), :vjp_p)
__has_controljac(f) = hasfield(typeof(f), :controljac)
__has_jac_prototype(f) = hasfield(typeof(f), :jac_prototype)
__has_controljac_prototype(f) = hasfield(typeof(f), :controljac_prototype)
__has_sparsity(f) = hasfield(typeof(f), :sparsity)
__has_mass_matrix(f) = hasfield(typeof(f), :mass_matrix)
__has_syms(f) = hasfield(typeof(f), :syms)
__has_indepsym(f) = hasfield(typeof(f), :indepsym)
__has_paramsyms(f) = hasfield(typeof(f), :paramsyms)
__has_observed(f) = hasfield(typeof(f), :observed)
__has_analytic(f) = hasfield(typeof(f), :analytic)
__has_colorvec(f) = hasfield(typeof(f), :colorvec)
__has_sys(f) = hasfield(typeof(f), :sys)
__has_analytic_full(f) = hasfield(typeof(f), :analytic_full)
__has_resid_prototype(f) = hasfield(typeof(f), :resid_prototype)
__has_nlstep_data(f) = hasfield(typeof(f), :nlstep_data)
function __has_initializeprob(f)
    return has_initialization_data(f) && hasfield(typeof(f.initialization_data), :initializeprob)
end
function __has_update_initializeprob!(f)
    return has_initialization_data(f) &&
        hasfield(typeof(f.initialization_data), :update_initializeprob!)
end
function __has_initializeprobmap(f)
    return has_initialization_data(f) &&
        hasfield(typeof(f.initialization_data), :initializeprobmap)
end
function __has_initializeprobpmap(f)
    return has_initialization_data(f) &&
        hasfield(typeof(f.initialization_data), :initializeprobpmap)
end
__has_initialization_data(f) = hasfield(typeof(f), :initialization_data)
__has_polynomialize(f) = hasfield(typeof(f), :polynomialize)
__has_unpolynomialize(f) = hasfield(typeof(f), :unpolynomialize)
__has_denominator(f) = hasfield(typeof(f), :denominator)
__has_cost(f) = hasfield(typeof(f), :cost)
__has_equality(f) = hasfield(typeof(f), :equality)
__has_inequality(f) = hasfield(typeof(f), :inequality)
__has_f_prototype(f) = hasfield(typeof(f), :f_prototype)

# compatibility
has_invW(f::AbstractSciMLFunction) = false
"""
    has_analytic(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` analytic solution callback.

Analytic callbacks are optional and are mainly used by solvers and tests to
compare numerical and exact solutions. The expected callback signature depends
on the concrete function type, matching the independent variables described by
that type's docstring.
"""
has_analytic(f::AbstractSciMLFunction) = __has_analytic(f) && f.analytic !== nothing
"""
    has_jac(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` Jacobian callback.

For differential equation functions this is usually the Jacobian with respect to
the state variable. For implicit functions such as DAEs, the concrete function
docstring defines the Jacobian convention. Solver code should query this trait
before accessing `f.jac`.
"""
has_jac(f::AbstractSciMLFunction) = __has_jac(f) && f.jac !== nothing
has_jac_u(f::AbstractSciMLFunction) = __has_jac_u(f) && f.jac_u !== nothing
has_jac_du(f::AbstractSciMLFunction) = __has_jac_du(f) && f.jac_du !== nothing
"""
    has_jvp(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` Jacobian-vector product callback.

When true, solvers may use `f.jvp` to apply the Jacobian to a direction without
materializing the full Jacobian. The callback must follow the in-place or
out-of-place convention of the concrete function wrapper.
"""
has_jvp(f::AbstractSciMLFunction) = __has_jvp(f) && f.jvp !== nothing
"""
    has_vjp(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` vector-Jacobian product callback.

When true, solvers or sensitivity algorithms may use `f.vjp` to apply the
adjoint Jacobian action without materializing the full Jacobian. The callback
signature is defined by the concrete function type.
"""
has_vjp(f::AbstractSciMLFunction) = __has_vjp(f) && f.vjp !== nothing
"""
    has_tgrad(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` time-gradient callback.

The time-gradient callback represents the derivative of the model function with
respect to the independent variable while holding the state and parameters fixed.
It is only meaningful for function types with an explicit independent variable.
"""
has_tgrad(f::AbstractSciMLFunction) = __has_tgrad(f) && f.tgrad !== nothing
has_Wfact(f::AbstractSciMLFunction) = __has_Wfact(f) && f.Wfact !== nothing
has_Wfact_t(f::AbstractSciMLFunction) = __has_Wfact_t(f) && f.Wfact_t !== nothing
"""
    has_paramjac(f::AbstractSciMLFunction) -> Bool

Return whether `f` carries a non-`nothing` parameter-Jacobian callback.

When this returns `true`, sensitivity or solver code may use `f.paramjac` to evaluate
the derivative of the model function with respect to parameters without selecting an
automatic-differentiation fallback. The callback must follow the in-place or
out-of-place convention of `f`.
"""
has_paramjac(f::AbstractSciMLFunction) = __has_paramjac(f) && f.paramjac !== nothing

"""
    has_vjp_p(f::AbstractSciMLFunction) -> Bool

Return whether `f` carries a non-`nothing` parameter vector-Jacobian-product callback.

When this returns `true`, sensitivity or solver code may use `f.vjp_p` to apply the
adjoint derivative with respect to parameters without materializing a parameter
Jacobian. The callback must follow the in-place or out-of-place convention of `f`.
"""
has_vjp_p(f::AbstractSciMLFunction) = __has_vjp_p(f) && f.vjp_p !== nothing
"""
    has_sys(f::AbstractSciMLFunction)

Return whether `f` carries a non-`nothing` symbolic system.

The system is the symbolic description the function was generated from, such as
a ModelingToolkit system or a `SymbolicIndexingInterface.SymbolCache`. It backs
symbolic indexing and the initialization pipeline, so code that must keep a
problem's `u0`/`p` in a form those paths can read should query this trait rather
than inspecting `f.sys`, which is absent on function types that carry no system.
"""
has_sys(f::AbstractSciMLFunction) = __has_sys(f) && f.sys !== nothing
"""
    has_initializeprob(f::AbstractSciMLFunction) -> Bool

Return whether `f` supplies an initialization problem through its initialization
metadata.

Solver packages use this trait before selecting a DAE or nonlinear
initialization path. Function-container implementations that follow the
`AbstractSciMLFunction` initialization-data layout inherit the default method;
custom function containers may specialize it only when they provide an
equivalent initialization-problem contract.

!!! warning "Developer API, not user API"
    Application code should select initialization through problem and solver
    keywords rather than query this trait.

# Example
```julia
if SciMLBase.has_initializeprob(prob.f)
    initialize_with_problem!(integrator)
end
```
"""
function has_initializeprob(f::AbstractSciMLFunction)
    return __has_initializeprob(f) && f.initialization_data.initializeprob !== nothing
end
function has_update_initializeprob!(f::AbstractSciMLFunction)
    return __has_update_initializeprob!(f) &&
        f.initialization_data.update_initializeprob! !== nothing
end
function has_initializeprobmap(f::AbstractSciMLFunction)
    return __has_initializeprobmap(f) && f.initialization_data.initializeprobmap !== nothing
end
function has_initializeprobpmap(f::AbstractSciMLFunction)
    return __has_initializeprobpmap(f) && f.initialization_data.initializeprobpmap !== nothing
end
"""
    has_initialization_data(f)

Return whether `f` carries non-`nothing` initialization metadata.

Initialization data stores problem-level initialization hooks such as an
initialization problem, an updater for that problem, and parameter/state mapping
functions. Solvers should query this trait before using those hooks.
"""
function has_initialization_data(f)
    return __has_initialization_data(f) && f.initialization_data !== nothing
end
has_polynomialize(f) = __has_polynomialize(f) && f.polynomialize !== nothing
has_unpolynomialize(f) = __has_unpolynomialize(f) && f.unpolynomialize !== nothing
has_denominator(f) = __has_denominator(f) && f.denominator !== nothing

function has_syms(f::AbstractSciMLFunction)
    return if __has_syms(f)
        f.syms !== nothing
    else
        !isempty(variable_symbols(f))
    end
end
function has_indepsym(f::AbstractSciMLFunction)
    return if __has_indepsym(f)
        f.indepsym !== nothing
    else
        !isempty(independent_variable_symbols(f))
    end
end
function has_paramsyms(f::AbstractSciMLFunction)
    return if __has_paramsyms(f)
        f.paramsyms !== nothing
    else
        !isempty(parameter_symbols(f))
    end
end
"""
    has_observed(f::AbstractSciMLFunction) -> Bool

Return whether `f` carries a non-default observed-quantity callback.

Observed callbacks define derived quantities evaluated from a problem state, parameters,
and independent variable. A `true` result means downstream code may use the documented
observed-function interface; a `false` result means it must not inspect `f.observed`.
"""
function has_observed(f::AbstractSciMLFunction)
    return __has_observed(f) && f.observed !== DEFAULT_OBSERVED && f.observed !== nothing
end
has_colorvec(f::AbstractSciMLFunction) = __has_colorvec(f) && f.colorvec !== nothing

# Check the SplitFunction's own fields first before delegating to f.f1
function has_jac(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_jac(f) && f.jac !== nothing) || has_jac(f.f1)
end
function has_jvp(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_jvp(f) && f.jvp !== nothing) || has_jvp(f.f1)
end
function has_vjp(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_vjp(f) && f.vjp !== nothing) || has_vjp(f.f1)
end
function has_tgrad(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_tgrad(f) && f.tgrad !== nothing) || has_tgrad(f.f1)
end
function has_Wfact(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_Wfact(f) && f.Wfact !== nothing) || has_Wfact(f.f1)
end
function has_Wfact_t(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_Wfact_t(f) && f.Wfact_t !== nothing) || has_Wfact_t(f.f1)
end
function has_paramjac(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_paramjac(f) && f.paramjac !== nothing) || has_paramjac(f.f1)
end
function has_vjp_p(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_vjp_p(f) && f.vjp_p !== nothing) || has_vjp_p(f.f1)
end
function has_colorvec(f::Union{SplitFunction, SplitSDEFunction})
    return (__has_colorvec(f) && f.colorvec !== nothing) || has_colorvec(f.f1)
end

has_jac(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_jac(f.f1)
has_jvp(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_jvp(f.f1)
has_vjp(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_vjp(f.f1)
has_tgrad(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_tgrad(f.f1)
has_Wfact(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_Wfact(f.f1)
has_Wfact_t(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_Wfact_t(f.f1)
has_paramjac(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_paramjac(f.f1)
has_vjp_p(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_vjp_p(f.f1)
has_colorvec(f::Union{DynamicalODEFunction, DynamicalDDEFunction}) = has_colorvec(f.f1)

has_jac(f::DynamicalBVPFunction) = has_jac(f.f)
has_jvp(f::DynamicalBVPFunction) = has_jvp(f.f)
has_vjp(f::DynamicalBVPFunction) = has_vjp(f.f)
has_tgrad(f::DynamicalBVPFunction) = has_tgrad(f.f)
has_Wfact(f::DynamicalBVPFunction) = has_Wfact(f.f)
has_Wfact_t(f::DynamicalBVPFunction) = has_Wfact_t(f.f)
has_paramjac(f::DynamicalBVPFunction) = has_paramjac(f.f)
has_vjp_p(f::DynamicalBVPFunction) = has_vjp_p(f.f)
has_colorvec(f::DynamicalBVPFunction) = has_colorvec(f.f)

has_jac(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_jac(f.f)
has_jvp(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_jvp(f.f)
has_vjp(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_vjp(f.f)
has_tgrad(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_tgrad(f.f)
has_Wfact(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_Wfact(f.f)
has_Wfact_t(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_Wfact_t(f.f)
has_paramjac(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_paramjac(f.f)
has_vjp_p(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_vjp_p(f.f)
has_colorvec(f::Union{UDerivativeWrapper, UJacobianWrapper}) = has_colorvec(f.f)

has_jac(f::JacobianWrapper) = has_jac(f.f)
has_jvp(f::JacobianWrapper) = has_jvp(f.f)
has_vjp(f::JacobianWrapper) = has_vjp(f.f)
has_tgrad(f::JacobianWrapper) = has_tgrad(f.f)
has_Wfact(f::JacobianWrapper) = has_Wfact(f.f)
has_Wfact_t(f::JacobianWrapper) = has_Wfact_t(f.f)
has_paramjac(f::JacobianWrapper) = has_paramjac(f.f)
has_vjp_p(f::JacobianWrapper) = has_vjp_p(f.f)
has_colorvec(f::JacobianWrapper) = has_colorvec(f.f)

for _fieldname in fieldnames(NonlinearFunction)
    fnname = Symbol(:has_, _fieldname)
    @eval function $(fnname)(f::HomotopyNonlinearFunction)
        return $(fnname)(f.f)
    end
end

is_split_function(x) = is_split_function(typeof(x))
is_split_function(::Type) = false
function is_split_function(::Type{T}) where {
        T <: Union{
            SplitFunction, SplitSDEFunction, DynamicalODEFunction,
            DynamicalDDEFunction, DynamicalSDEFunction, HomotopyNonlinearFunction,
        },
    }
    return true
end

split_function_f_wrapper(::Type{<:SplitFunction}) = ODEFunction
split_function_f_wrapper(::Type{<:SplitSDEFunction}) = SDEFunction
split_function_f_wrapper(::Type{<:DynamicalODEFunction}) = ODEFunction
split_function_f_wrapper(::Type{<:DynamicalDDEFunction}) = DDEFunction
split_function_f_wrapper(::Type{<:DynamicalSDEFunction}) = DDEFunction
split_function_f_wrapper(::Type{<:HomotopyNonlinearFunction}) = NonlinearFunction

######### Additional traits

islinear(::AbstractDiffEqFunction) = false
islinear(f::ODEFunction) = islinear(f.f)
islinear(f::SplitFunction) = islinear(f.f1)

"""
    IncrementingODEFunction{iip, specialize}(f)
    IncrementingODEFunction{iip}(f)
    IncrementingODEFunction(f)

Wrap an ODE model that supports solver-specific incrementing evaluations.

This is a thin [`AbstractODEFunction`](@ref) wrapper: calls and keyword
arguments are forwarded directly to `f`, while `iip` records the mutation
convention and `specialize` follows the SciML function specialization interface.
It does not add derivative metadata or transform an ordinary ODE right-hand
side into an incrementing one.

Low-storage Runge-Kutta solvers commonly call an in-place wrapped function as
`f(du, u, p, t, alpha, beta)` and require it to compute
`du = alpha * F(u, p, t) + beta * du`. The selected solver owns the exact extra
call forms and semantics, so the model must implement every form that solver
uses. Use `IncrementingODEFunction{true}(f)` or
`IncrementingODEFunction{false}(f)` when optional arguments or multiple methods
make arity-based in-place inference ambiguous.

See [`IncrementingODEProblem`](@ref) for the constructor that records the
matching problem tag.
"""
struct IncrementingODEFunction{iip, specialize, F} <: AbstractODEFunction{iip}
    f::F
end

function IncrementingODEFunction{iip, specialize}(f) where {iip, specialize}
    _f = prepare_function(f)
    return IncrementingODEFunction{iip, specialize, typeof(_f)}(_f)
end

function IncrementingODEFunction{iip}(f) where {iip}
    return IncrementingODEFunction{iip, DEFAULT_SPECIALIZATION}(f)
end
function IncrementingODEFunction(f)
    return IncrementingODEFunction{isinplace(f, 7), DEFAULT_SPECIALIZATION}(f)
end

(f::IncrementingODEFunction)(args...; kwargs...) =
    invoke_with_despecialized_parameters(f.f, args; kwargs...)

for S in [
        :ODEFunction
        :DiscreteFunction
        :DAEFunction
        :DDEFunction
        :SDEFunction
        :RODEFunction
        :SDDEFunction
        :NonlinearFunction
        :IntervalNonlinearFunction
        :IncrementingODEFunction
        :BVPFunction
        :DynamicalBVPFunction
        :IntegralFunction
        :BatchIntegralFunction
    ]
    @eval begin
        # Keep the specialization of the type being rebuilt: `@set f.x = ...` on a
        # `FullSpecialize` function must not come back `AutoSpecialize`. The default
        # applies only when the type leaves it unbound. The field parameters are always
        # narrowed to the new values' types, which callers such as DiffEqBase rely on
        # after `widen_bounded_type_params`.
        function ConstructionBase.constructorof(::Type{T}) where {iip, T <: $S{iip}}
            P = Base.unwrap_unionall(T).parameters[2]
            specialize = P isa TypeVar ? DEFAULT_SPECIALIZATION : P
            return (args...) -> $S{iip, specialize, map(typeof, args)...}(args...)
        end
    end
end

# The two-function types rebuild the way their constructors build them: raw callbacks
# are wrapped, the in-place flag follows the new components and mixed modes throw.
for (S, W, n, wrap_op) in [
        (:SplitFunction, :ODEFunction, 4, true),
        (:DynamicalODEFunction, :ODEFunction, 5, false),
        (:DynamicalDDEFunction, :DDEFunction, 6, false),
        (:SplitSDEFunction, :SDEFunction, 4, true),
        (:DynamicalSDEFunction, :SDEFunction, 5, false),
    ]
    g = W === :SDEFunction ? (:(first(args)),) : ()
    @eval function ConstructionBase.constructorof(::Type{T}) where {iip, T <: $S{iip}}
        P = Base.unwrap_unionall(T).parameters[2]
        specialize = P isa TypeVar ? DEFAULT_SPECIALIZATION : P
        return function (f1, f2, args...)
            f1 = _wrap_split_component($W, f1, $n, iip, $(g...))
            f2 = _wrap_split_component($W, f2, $n, iip, $(g...))
            newiip = _split_components_iip(iip, f1, f2)
            # Operators take the new mode, which only the other components decide.
            if $wrap_op
                f1 = _wrap_split_operator($W, f1, newiip, $(g...))
                f2 = _wrap_split_operator($W, f2, newiip, $(g...))
            end
            # The `NoSpecialize` layout erases each field to its declared bound.
            params = specialize === NoSpecialize ? fieldtypes($S) :
                map(typeof, (f1, f2, args...))
            return $S{newiip, specialize, params...}(f1, f2, args...)
        end
    end
end

function _wrap_split_component(W, f, n, iip, g...)
    (f isa W || f === nothing) && return f
    if f isa AbstractSciMLOperator
        W === DDEFunction && throw(
            ArgumentError(
                "a DynamicalDDEFunction component cannot be a bare SciMLOperator, " *
                    "since it would be called as f(v, u, h, p, t); wrap it in a callback"
            )
        )
        return f
    end
    return W{isinplace(f, n, "f", iip)}(f, g...)
end

_wrap_split_operator(W, f, iip, g...) = f isa AbstractSciMLOperator ? W{iip}(f, g...) : f

_split_component_iip(f::Union{Nothing, AbstractSciMLOperator}) = nothing
function _split_component_iip(f)
    return f.f isa Union{Nothing, AbstractSciMLOperator} ? nothing : isinplace(f)
end

function _split_components_iip(iip, f1, f2)
    m1 = _split_component_iip(f1)
    m2 = _split_component_iip(f2)
    m1 === nothing && return m2 === nothing ? iip : m2
    m2 === nothing || m1 == m2 || throw(NonconformingFunctionsError(["f2"]))
    return m1
end

# As above, with the specialization stored after the field types. The type parameters
# list the AD type before the objective, the fields store them the other way around.
function ConstructionBase.constructorof(::Type{T}) where {iip, T <: OptimizationFunction{iip}}
    P = last(Base.unwrap_unionall(T).parameters)
    specialize = P isa TypeVar ? FullSpecialize : P
    return function (f, adtype, args...)
        return OptimizationFunction{
            iip, typeof(adtype), typeof(f), map(typeof, args)..., specialize,
        }(f, adtype, args...)
    end
end

# Default ConstructionBase.getproperties uses `getproperty.((obj,), names)`, which
# compiles broadcast/`convert` MethodInstances on fully open types like
# `ODEFunction` / `DynamicalODEFunction` (NTuple{19,Symbol} field-name tuples).
# Those instances sit in SciMLBase's precompile cache, get invalidated when
# Symbolics' BroadcastStyle methods are present (MTK load order), and then
# `@recompile_invalidations` tries to rebuild them — hitting Julia's
# "irinterp is unable to handle heavy recursion correctly" internal error
# (https://discourse.julialang.org/t/139291). A generated getfield-only path
# keeps remake / Accessors off that broadcast edge set.
@generated function ConstructionBase.getproperties(func::T) where {
        T <:
        AbstractSciMLFunction,
    }
    names = fieldnames(T)
    vals = Expr(:tuple, (:(getfield(func, $(QuoteNode(n)))) for n in names)...)
    return :(NamedTuple{$names}($vals))
end

const EMPTY_SYMBOLCACHE = SymbolCache()

function SymbolicIndexingInterface.symbolic_container(fn::AbstractSciMLFunction)
    return has_sys(fn) ? fn.sys : EMPTY_SYMBOLCACHE
end

function SymbolicIndexingInterface.is_observed(fn::AbstractSciMLFunction, sym)
    return has_sys(fn) ? is_observed(fn.sys, sym) : has_observed(fn)
end

function SymbolicIndexingInterface.observed(fn::AbstractSciMLFunction, sym)
    if has_observed(fn) && fn.observed !== DEFAULT_OBSERVED &&
            fn.observed !== DEFAULT_OBSERVED_NO_TIME
        if hasmethod(fn.observed, Tuple{Any})
            return fn.observed(sym)
        else
            return (args...) -> fn.observed(sym, args...)
        end
    end
    if has_sys(fn) &&
            hasmethod(SymbolicIndexingInterface.observed, Tuple{typeof(fn.sys), typeof(sym)})
        return SymbolicIndexingInterface.observed(fn.sys, sym)
    end
    error("SciMLFunction does not have observed")
end

function SymbolicIndexingInterface.observed(fn::AbstractSciMLFunction, sym::Symbol)
    return SymbolicIndexingInterface.observed(fn, getproperty(fn.sys, sym))
end

SymbolicIndexingInterface.constant_structure(::AbstractSciMLFunction) = true

SymbolicIndexingInterface.symbolic_container(fn::HomotopyNonlinearFunction) = fn.f
function SymbolicIndexingInterface.is_observed(fn::HomotopyNonlinearFunction, sym)
    return is_observed(symbolic_container(fn), sym)
end
function SymbolicIndexingInterface.observed(fn::HomotopyNonlinearFunction, sym)
    return SymbolicIndexingInterface.observed(symbolic_container(fn), sym)
end
function SymbolicIndexingInterface.observed(fn::HomotopyNonlinearFunction, sym::Symbol)
    return SymbolicIndexingInterface.observed(symbolic_container(fn), sym)
end

function Base.getproperty(x::HomotopyNonlinearFunction, sym::Symbol)
    if hasfield(HomotopyNonlinearFunction, sym)
        return getfield(x, sym)
    elseif hasfield(NonlinearFunction, sym)
        return getfield(getfield(x, :f), sym)
    elseif (
            sym == :initializeprob || sym == :update_initializeprob! ||
                sym == :initializeprobmap || sym == :initializeprobpmap
        )
        f = getfield(x, :f)
        if f.initialization_data === nothing
            return nothing
        else
            return getproperty(f.initialization_data, sym)
        end
    end
end

function Base.getproperty(x::AbstractSciMLFunction, sym::Symbol)
    if __has_initialization_data(x) &&
            (
            sym == :initializeprob || sym == :update_initializeprob! ||
                sym == :initializeprobmap || sym == :initializeprobpmap
        )
        if x.initialization_data === nothing
            return nothing
        else
            return getproperty(x.initialization_data, sym)
        end
    end
    return getfield(x, sym)
end
