"""
$(TYPEDEF)

Legacy marker for the standard SDE problem representation.

The standard SDE layout is represented by `SDEProblem` itself: drift function,
diffusion function, initial state, time span, parameters, noise metadata, and
solver keywords. Current SDE constructors do not store a separate
`problem_type` field for this marker, so solver implementations should dispatch
on `AbstractSDEProblem` and the problem's function type instead of depending on
`StandardSDEProblem`.
"""
struct StandardSDEProblem end

"""

Defines an stochastic differential equation (SDE) problem.
Documentation Page: <https://docs.sciml.ai/DiffEqDocs/stable/types/sde_types/>

## Mathematical Specification of a SDE Problem

To define an SDE Problem, you simply need to give the forcing function `f`,
the noise function `g`, and the initial condition `u₀` which define an SDE:

```math
du = f(u,p,t) \\, dt + ∑ᵢ gᵢ(u,p,t) \\, dWⁱ
```

`f` and `g` should be specified as `f(u,p,t)` and  `g(u,p,t)` respectively, and `u₀`
should be an AbstractArray whose geometry matches the desired geometry of `u`.
Note that we are not limited to numbers or vectors for `u₀`; one is allowed to
provide `u₀` as arbitrary matrices / higher dimension tensors as well. A vector
of `g`s can also be defined to determine an SDE of higher Ito dimension.

## Problem Type

Wraps the data which defines an SDE problem

```math
u = f(u,p,t) \\, dt + ∑ᵢ gᵢ(u,p,t) \\, dWⁱ
```

with initial condition `u0`.

### Constructors

- `SDEProblem(f::SDEFunction,u0,tspan,p=NullParameters();noise=WHITE_NOISE,noise_rate_prototype=nothing)`
- `SDEProblem{isinplace,specialize}(f,g,u0,tspan,p=NullParameters();noise=WHITE_NOISE,noise_rate_prototype=nothing)` :
  Defines the SDE with the specified functions. The default noise is `WHITE_NOISE`.
  `isinplace` optionally sets whether the function is inplace or not. This is
  determined automatically, but not inferred. `specialize` optionally controls
  the specialization level. See
  [Specialization Levels](https://docs.sciml.ai/SciMLBase/stable/interfaces/Problems/#specialization_levels)
  for more details. The default is `AutoSpecialize`.

Parameters are optional, and if not given then a `NullParameters()` singleton
will be used which will throw nice errors if you try to index non-existent
parameters. Any extra keyword arguments are passed on to the solvers. For example,
if you set a `callback` in the problem, then that `callback` will be added in
every solve call.

For specifying Jacobians and mass matrices, see the
[SciMLFunctions interface](https://docs.sciml.ai/SciMLBase/stable/interfaces/SciMLFunctions/)
page.

### Fields

* `f`: The drift function in the SDE.
* `g`: The noise function in the SDE.
* `u0`: The initial condition.
* `tspan`: The timespan for the problem.
* `p`: The optional parameters for the problem. Defaults to `NullParameters`.
* `noise`: The noise process applied to the noise upon generation. Defaults to
  Gaussian white noise. For information on defining different noise processes,
  see the [noise process documentation](https://docs.sciml.ai/DiffEqDocs/stable/features/noise_process/).
* `noise_rate_prototype`: A prototype type instance for the noise rates, that
  is the output `g`. It can be any type which overloads `A_mul_B!` with itself
  being the middle argument. Commonly, this is a matrix or sparse matrix. If
  this is not given, it defaults to `nothing`, which means the problem should
  be interpreted as having diagonal noise.
* `kwargs`: The keyword arguments passed onto the solves.

## Example Problems

Examples problems can be found in [DiffEqProblemLibrary.jl](https://github.com/SciML/DiffEqProblemLibrary.jl).

To use a sample problem, such as `prob_sde_linear`, you can do something like:

```julia
#] add SDEProblemLibrary
using SDEProblemLibrary
prob = SDEProblemLibrary.prob_sde_linear
sol = solve(prob)
```
"""
struct SDEProblem{uType, tType, isinplace, P, NP, F, G, K, ND} <:
    AbstractSDEProblem{uType, tType, isinplace, ND}
    f::F
    g::G
    u0::uType
    tspan::tType
    p::P
    noise::NP
    kwargs::K
    noise_rate_prototype::ND
    seed::UInt64
    @add_kwonly function SDEProblem{iip}(
            f::AbstractSDEFunction{iip}, u0,
            tspan, p = NullParameters();
            noise_rate_prototype = nothing,
            noise = nothing, seed = UInt64(0),
            kwargs...
        ) where {iip}
        _u0 = prepare_initial_state(u0)
        _tspan = promote_tspan(tspan)
        warn_paramtype(p)
        new{
            typeof(_u0), typeof(_tspan),
            isinplace(f), typeof(p),
            typeof(noise), typeof(f), typeof(f.g),
            typeof(kwargs),
            typeof(noise_rate_prototype),
        }(
            f, f.g, _u0, _tspan, p,
            noise, kwargs,
            noise_rate_prototype, seed
        )
    end

    function SDEProblem{iip}(f, g, u0, tspan, p = NullParameters(); kwargs...) where {iip}
        return SDEProblem(SDEFunction{iip}(f, g), u0, tspan, p; kwargs...)
    end

    @add_kwonly function SDEProblem{iip, specialize}(
            f, g, u0, tspan, p = NullParameters();
            kwargs...
        ) where {iip, specialize}
        return SDEProblem{iip}(
            SDEFunction{iip, specialize}(f, g), u0, tspan, p; kwargs...
        )
    end
end

function SDEProblem(f::AbstractSDEFunction, u0, tspan, p = NullParameters(); kwargs...)
    return SDEProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end

function SDEProblem(f, g, u0, tspan, p = NullParameters(); kwargs...)
    iip = isinplace(f, 4)
    return SDEProblem{iip}(SDEFunction{iip}(f, g), u0, tspan, p; kwargs...)
end

function ConstructionBase.constructorof(::Type{P}) where {P <: SDEProblem}
    return function ctor(f, g, u0, tspan, p, noise, kw, noise_rate_prototype, seed)
        if f isa AbstractSDEFunction
            iip = isinplace(f)
            if g !== f.g
                f = remake(f; g)
            end
            return SDEProblem{iip}(
                f, u0, tspan, p; kw..., noise, noise_rate_prototype, seed
            )
        else
            iip = isinplace(f, 4)
            return SDEProblem{iip}(
                f, g, u0, tspan, p; kw..., noise, noise_rate_prototype, seed
            )
        end
    end
end

"""
$(TYPEDEF)

Marker supertype for split SDE constructor tags.

Concrete subtypes represent SDEs whose drift is supplied in split form, for
example a linear or stiff part plus a nonlinear part. Constructors use these
tags to route through the standard `SDEProblem` storage with a
`SplitSDEFunction`; solvers should generally inspect the function object rather
than dispatching on this abstract marker.
"""
abstract type AbstractSplitSDEProblem end

"""
$(TYPEDEF)

Constructor tag for split SDE problems.

`SplitSDEProblem{iip}` records the in-place convention of the split SDE
function while building an `SDEProblem` whose function is a `SplitSDEFunction`.
The tag is a construction helper, not a separate stored problem object returned
by `solve`.
"""
struct SplitSDEProblem{iip} <: AbstractSplitSDEProblem end
# u' = Au + f
#=
function SplitSDEProblem(f1, f2, g, u0, tspan, p = NullParameters(); kwargs...)
    SplitSDEProblem(SplitSDEFunction(f1, f2, g), g, u0, tspan, p; kwargs...)
end
=#
function SplitSDEProblem{iip}(
        f1, f2, g, u0, tspan, p = NullParameters(); kwargs...
    ) where {iip}
    return SplitSDEProblem{iip}(SplitSDEFunction(f1, f2, g), u0, tspan, p; kwargs...)
end

function SplitSDEProblem(f1, f2, g, u0, tspan, p = NullParameters(); kwargs...)
    ff = SplitSDEFunction(f1, f2, g)
    return SplitSDEProblem{isinplace(ff)}(ff, u0, tspan, p; kwargs...)
end

function SplitSDEProblem(f::SplitSDEFunction, u0, tspan, p = NullParameters(); kwargs...)
    return SplitSDEProblem{isinplace(f)}(f, u0, tspan, p; kwargs...)
end

function SplitSDEProblem{iip}(
        f::SplitSDEFunction, u0, tspan, p = NullParameters();
        _func_cache = nothing, kwargs...
    ) where {iip}
    if f._func_cache === nothing && iip
        _func_cache = similar(u0)
        _f = SplitSDEFunction{iip}(
            f.f1, f.f2, f.g; f.mass_matrix,
            _func_cache, f.analytic
        )
    else
        _f = f
    end
    return SDEProblem(_f, u0, tspan, p; kwargs...)
end

"""
$(TYPEDEF)

Marker supertype for dynamical SDE constructor tags.

Dynamical SDE constructors preserve the partitioned `(v, u)` structure at
construction time and then store the problem as an `SDEProblem` with an
`ArrayPartition` state and `DynamicalSDEFunction`.
"""
abstract type AbstractDynamicalSDEProblem end

"""
$(TYPEDEF)

Constructor tag for dynamical SDE problems.

`DynamicalSDEProblem{iip}` records the in-place convention used when converting
partitioned stochastic dynamics into the common `SDEProblem` representation.
Solver code should normally work with the resulting `SDEProblem` and its
`DynamicalSDEFunction`.
"""
struct DynamicalSDEProblem{iip} <: AbstractDynamicalSDEProblem end

function DynamicalSDEProblem(f1, f2, g, v0, u0, tspan, p = NullParameters(); kwargs...)
    ff = DynamicalSDEFunction(f1, f2, g)
    return DynamicalSDEProblem{isinplace(ff)}(ff, v0, u0, tspan, p; kwargs...)
end

function DynamicalSDEProblem{iip}(
        f1, f2, g, v0, u0, tspan, p = NullParameters(); kwargs...
    ) where {iip}
    ff = DynamicalSDEFunction(f1, f2, g)
    return DynamicalSDEProblem{iip}(ff, v0, u0, tspan, p; kwargs...)
end

function DynamicalSDEProblem(
        f::DynamicalSDEFunction, v0, u0, tspan,
        p = NullParameters(); kwargs...
    )
    return DynamicalSDEProblem{isinplace(f)}(f, v0, u0, tspan, p; kwargs...)
end

function DynamicalSDEProblem{iip}(
        f::DynamicalSDEFunction, v0, u0, tspan,
        p = NullParameters();
        _func_cache = nothing, kwargs...
    ) where {iip}
    if f._func_cache === nothing && iip
        _func_cache = similar(u0)
        _f = DynamicalSDEFunction{iip}(
            f.f1, f.f2, f.g; f.mass_matrix,
            _func_cache, f.analytic
        )
    else
        _f = f
    end
    return SDEProblem(_f, ArrayPartition(v0, u0), tspan, p; kwargs...)
end

"""
    SDEAliasSpecifier(;
        alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
        alias_tstops = nothing, alias_jumps = nothing, alias = nothing
    )

Control which `SDEProblem` inputs and solver option arrays may be aliased.

`alias_u0` controls the initial state, `alias_p` controls the parameter object,
`alias_f` controls the SDE function object, `alias_tstops` controls the
`tstops` vector, and `alias_jumps` controls jump process data when the problem is
wrapped in a jump problem. A value of `nothing` delegates to the solver default.
Set `alias = true` or `alias = false` to apply the same policy to all stored
fields.

The constructor also accepts `alias_du0` for compatibility with related
differential-equation alias constructors; `SDEAliasSpecifier` does not store a
separate `du0` alias field.

### Keywords

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the SDE function object.
* `alias_u0::Union{Bool, Nothing}`: alias the `u0` array.
* `alias_tstops::Union{Bool, Nothing}`: alias the `tstops` array.
* `alias_jumps::Union{Bool, Nothing}`: alias jump process data.
* `alias::Union{Bool, Nothing}`: set every stored field of the `SDEAliasSpecifier`.
"""
struct SDEAliasSpecifier{P, F, U0, TS, J} <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}
    alias_u0::Union{Bool, Nothing}
    alias_tstops::Union{Bool, Nothing}
    alias_jumps::Union{Bool, Nothing}

    function SDEAliasSpecifier(;
            alias_p = nothing, alias_f = nothing, alias_u0 = nothing,
            alias_du0 = nothing, alias_tstops = nothing, alias_jumps = nothing, alias = nothing
        )
        return if alias == true
            new{true, true, true, true, true}(true, true, true, true, true)
        elseif alias == false
            new{false, false, false, false, false}(false, false, false, false, false)
        elseif isnothing(alias)
            flags = _alias_flags(alias_p, alias_f, alias_u0, alias_tstops, alias_jumps)
            new{flags...}(flags...)
        end
    end
end

function Base.getproperty(
        ::SDEAliasSpecifier{P, F, U0, TS, J}, s::Symbol
    ) where {P, F, U0, TS, J}
    s === :alias_p && return P
    s === :alias_f && return F
    s === :alias_u0 && return U0
    s === :alias_tstops && return TS
    s === :alias_jumps && return J
    throw(ArgumentError("SDEAliasSpecifier has no field $s"))
end
Base.propertynames(::SDEAliasSpecifier) =
    (:alias_p, :alias_f, :alias_u0, :alias_tstops, :alias_jumps)
