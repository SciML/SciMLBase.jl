"""

Defines an integral problem.
Documentation Page: <https://docs.sciml.ai/Integrals/stable/>

## Mathematical Specification of an Integral Problem

Integral problems are multi-dimensional integrals defined as:

```math
∫_{lb}^{ub} f(u,p) du
```

where `p` are parameters. `u` is a `Number` or `AbstractVector`
whose geometry matches the space being integrated.
This space is bounded by the lower bound `lb` and upper bound `ub`,
which are `Number`s or `AbstractVector`s with the same geometry as `u`.

## Problem Type

### Constructors

```julia
IntegralProblem(f::AbstractIntegralFunction, domain, p = NullParameters(); kwargs...)
IntegralProblem(f::AbstractIntegralFunction, lb, ub, p = NullParameters(); kwargs...)
IntegralProblem(f, domain, p = NullParameters(); nout = nothing, batch = nothing, kwargs...)
IntegralProblem(f, lb, ub, p = NullParameters(); nout = nothing, batch = nothing, kwargs...)
```

- `f`: the integrand, callable function `y = f(u,p)` for out-of-place (default) or an
  `IntegralFunction` or `BatchIntegralFunction` for inplace and batching optimizations.
- domain: an object representing an integration domain, i.e. the tuple `(lb, ub)`.
- `lb`: DEPRECATED: Either a number or vector of lower bounds.
- `ub`: DEPRECATED: Either a number or vector of upper bounds.
- `p`: The parameters associated with the problem.
- `nout`: DEPRECATED (see `IntegralFunction`): length of the vector output of the integrand
  (by default the integrand is assumed to be scalar)
- `batch`: DEPRECATED (see `BatchIntegralFunction`): number of points the integrand can
  evaluate simultaneously (by default there is no batching)
- `kwargs`: Keyword arguments copied to the solvers.

Additionally, we can supply iip like `IntegralProblem{iip}(...)` as `true` or `false`
to declare at compile time whether the integrator function is in-place.

### Fields

The fields match the names of the constructor arguments.
"""
struct IntegralProblem{isinplace, P, F, T, K} <: AbstractIntegralProblem{isinplace}
    f::F
    domain::T
    p::P
    kwargs::K
    @add_kwonly function IntegralProblem{iip}(
            f::AbstractIntegralFunction{iip}, domain,
            p = NullParameters();
            kwargs...
        ) where {iip}
        warn_paramtype(p)
        new{iip, typeof(p), typeof(f), typeof(domain), typeof(kwargs)}(
            f,
            domain, p, kwargs
        )
    end
end

function IntegralProblem(
        f::AbstractIntegralFunction,
        domain,
        p = NullParameters();
        kwargs...
    )
    return IntegralProblem{isinplace(f)}(f, domain, p; kwargs...)
end

function IntegralProblem(f, args...; kwargs...)
    return IntegralProblem{isinplace(f, 3)}(f, args...; kwargs...)
end
function IntegralProblem{iip}(
        f, args...; kwargs...
    ) where {iip}
    g = if iip
        IntegralFunction(f, Array{Float64, 0}(undef))
    else
        IntegralFunction(f)
    end
    return IntegralProblem(g, args...; kwargs...)
end


"""

Defines a integral problem over pre-sampled data.
Documentation Page: <https://docs.sciml.ai/Integrals/stable/>

## Mathematical Specification of a data Integral Problem

Sampled integral problems are defined as:

```math
∑_i w_i y_i
```
where `y_i` are sampled values of the integrand, and `w_i` are weights
assigned by a quadrature rule, which depend on sampling points `x`.

## Problem Type

### Constructors

```julia
SampledIntegralProblem(y::AbstractArray, x::AbstractVector; dim = ndims(y), kwargs...)
```
- `y`: The sampled integrand, must be a subtype of `AbstractArray`.
  It is assumed that the values of `y` along dimension `dim`
  correspond to the integrand evaluated at sampling points `x`
- `x`: Sampling points, must be a subtype of `AbstractVector`.
- `dim`: Dimension along which to integrate. Defaults to the last dimension of `y`.
- `kwargs`: Keyword arguments copied to the solvers.

### Fields

The fields match the names of the constructor arguments.
"""
struct SampledIntegralProblem{Y, X, K} <: AbstractIntegralProblem{false}
    y::Y
    x::X
    dim::Int
    kwargs::K
    @add_kwonly function SampledIntegralProblem(
            y::AbstractArray, x::AbstractVector;
            dim = ndims(y),
            kwargs...
        )
        @assert dim <= ndims(y) "The integration dimension `dim` is larger than the number of dimensions of the integrand `y`"
        @assert length(x) == size(y, dim) "The integrand `y` must have the same length as the sampling points `x` along the integrated dimension."
        @assert axes(x, 1) == axes(y, dim) "The integrand `y` must obey the same indexing as the sampling points `x` along the integrated dimension."
        new{typeof(y), typeof(x), typeof(kwargs)}(y, x, dim, kwargs)
    end
end

"""
    IntegralAliasSpecifier(alias_p = nothing, alias_f = nothing, alias = nothing)

Control which `IntegralProblem` inputs a solver may alias.

`alias_p` controls the parameter object and `alias_f` controls the integrand
function object. A value of `nothing` delegates to the solver default. Pass the
third `alias` argument as `true` or `false` to apply the same policy to both
fields.

### Arguments

* `alias_p::Union{Bool, Nothing}`: alias the parameter object.
* `alias_f::Union{Bool, Nothing}`: alias the integrand function object.
* `alias::Union{Bool, Nothing}`: set every field of the `IntegralAliasSpecifier`.
"""
struct IntegralAliasSpecifier{P, F} <: AbstractAliasSpecifier
    alias_p::Union{Bool, Nothing}
    alias_f::Union{Bool, Nothing}

    function IntegralAliasSpecifier(alias_p = nothing, alias_f = nothing, alias = nothing)
        return if alias == true
            new{true, true}(true, true)
        elseif alias == false
            new{false, false}(false, false)
        elseif isnothing(alias)
            flags = _alias_flags(alias_p, alias_f)
            new{flags...}(flags...)
        end
    end
end

function Base.getproperty(::IntegralAliasSpecifier{P, F}, s::Symbol) where {P, F}
    s === :alias_p && return P
    s === :alias_f && return F
    throw(ArgumentError("IntegralAliasSpecifier has no field $s"))
end
Base.propertynames(::IntegralAliasSpecifier) = (:alias_p, :alias_f)
