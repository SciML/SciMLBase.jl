"""
$(TYPEDEF)

Base interface for time-domain clock objects.

Clocks describe the independent-variable times at which discrete quantities are
sampled or updated. SciMLBase defines periodic clocks, solver-step clocks,
continuous clocks, and event clocks as lightweight descriptors. Downstream
packages may store clocks in symbolic indexing metadata and solution discrete
time-series data so callers can evaluate `sol(clock[idx])` at the corresponding
times.

Clock objects are scalar descriptors for broadcasting, callable as `clock()`
for backwards-compatible code paths, and can be indexed to form an
[`IndexedClock`](@ref). Use the trait helpers [`isclock`](@ref),
[`issolverstepclock`](@ref), [`iscontinuous`](@ref), and
[`is_discrete_time_domain`](@ref) when code needs to branch on clock semantics.
"""
abstract type AbstractClock end

"""
$(TYPEDEF)

Clock representing the continuous independent-variable domain.

`ContinuousClock()` is used when a quantity should be interpreted on the same
continuous time axis as the solution itself. Indexing a continuous clock and
canonicalizing it against a saved time-series solution selects entries from
`sol.t`.
"""
struct ContinuousClock <: AbstractClock end

"""
$(TYPEDEF)

Clock with nominal periodic ticks.

`PeriodicClock(dt; phase = 0.0)` describes ticks separated by `dt`. A `dt` of
`nothing` means the interval has not been fixed and may be inferred by
downstream tooling. `phase` is stored as clock metadata for packages that need a
phase offset. A rational `dt` is stored as `Rational{Int}` (as `Rational{BigInt}`
if it does not fit), which allows downstream tooling to compute tick times
exactly, for example such that ticks of two clocks that coincide mathematically
are also equal as floating-point numbers. A rational `phase` is stored in the same
way when `dt` is rational or `nothing`. All other values are converted to
`Float64`. The type parameters `D` and `P` are the types of `dt` and `phase`.

Clocks are equal when their periods and phases are numerically equal and either
both or neither of the periods are rational, since the tick times of a clock with
a rational period are computed in exact arithmetic and those of a clock with a
floating-point period are not.

# Fields

$(TYPEDFIELDS)
"""
struct PeriodicClock{D <: Union{Nothing, Real}, P <: Real} <: AbstractClock
    """
    Nominal tick interval, or `nothing` when the interval is left for downstream
    inference.
    """
    dt::D
    """
    Phase offset metadata for the periodic clock.
    """
    phase::P
    function PeriodicClock(dt, phase)
        dt′ = _clock_dt(dt)
        phase′ = _clock_phase(dt′, phase)
        return new{typeof(dt′), typeof(phase′)}(dt′, phase′)
    end
end
# Rationals are stored in one integer type, such that numerically equal clocks
# have equal field types and therefore equal tick times.
function _clock_rational(x::Rational)
    n, d = numerator(x), denominator(x)
    fits = typemin(Int) <= n <= typemax(Int) && d <= typemax(Int)
    return fits ? Rational{Int}(x) : Rational{BigInt}(x)
end
_clock_dt(dt::Nothing) = dt
_clock_dt(dt::Rational) = _clock_rational(dt)
_clock_dt(dt) = Float64(dt)
_clock_phase(::Union{Nothing, Rational}, phase::Rational) = _clock_rational(phase)
_clock_phase(dt, phase) = Float64(phase)
_rational_period(c::PeriodicClock) = c.dt isa Rational
function Base.:(==)(a::PeriodicClock, b::PeriodicClock)
    return _rational_period(a) == _rational_period(b) && a.dt == b.dt && a.phase == b.phase
end
function Base.isequal(a::PeriodicClock, b::PeriodicClock)
    return _rational_period(a) == _rational_period(b) && isequal(a.dt, b.dt) &&
        isequal(a.phase, b.phase)
end
function Base.hash(c::PeriodicClock, h::UInt)
    return hash(c.phase, hash(c.dt, hash(_rational_period(c), hash(PeriodicClock, h))))
end
PeriodicClock(dt; phase = 0.0) = PeriodicClock(dt, phase)
PeriodicClock(; dt = nothing, phase = 0.0) = PeriodicClock(dt, phase)

"""
$(TYPEDEF)

Clock that ticks at accepted solver steps.

Solver-step clocks do not generally have equidistant ticks: adaptive step-size
selection and event handling can change the tick times. They are useful for
querying quantities saved on the solver's internal step sequence, but they are
not a fixed-sample-rate clock unless the solver itself is fixed-step and has no
events that alter the step sequence.
"""
struct SolverStepClock <: AbstractClock end

"""
$(TYPEDEF)

Clock identified by a named event.

`EventClock(id)` is a descriptor for event-triggered discrete time domains. The
event identity is stored in `id`; concrete event detection and storage semantics
are supplied by downstream packages that attach event-clock data to a solution
or symbolic system.

# Fields

$(TYPEDFIELDS)
"""
struct EventClock <: AbstractClock
    """
    Symbol identifying the event stream associated with this clock.
    """
    id::Symbol
end

"""
    Clocks

Backwards-compatible namespace for `ContinuousClock`, `PeriodicClock`,
`SolverStepClock`, and `EventClock`. New code can import these public clock
types directly from `SciMLBase`; the namespace remains available for code that
uses names such as `SciMLBase.Clocks.PeriodicClock`.
"""
module Clocks
    using ..SciMLBase: AbstractClock, ContinuousClock, PeriodicClock, SolverStepClock, EventClock
    const Type = AbstractClock
    export ContinuousClock, PeriodicClock, SolverStepClock, EventClock
end

# for backwards compatibility
"""
    TimeDomain

Backwards-compatible alias for [`AbstractClock`](@ref).

Use `TimeDomain` in old code paths that dispatch on clock-like time-domain
descriptors. New interface documentation should refer to `AbstractClock` and the
concrete clock types directly.
"""
const TimeDomain = AbstractClock

"""
    Continuous

Singleton [`ContinuousClock`](@ref) value for the continuous time domain.
"""
const Continuous = ContinuousClock()
(clock::TimeDomain)() = clock

Base.Broadcast.broadcastable(d::TimeDomain) = Ref(d)

"""
    Clock(dt)
    Clock(; phase = 0.0)

Construct the default [`PeriodicClock`](@ref).

`Clock(dt; phase = 0.0)` converts numeric `dt` values to a periodic clock with
that tick interval. Rational and `Float64` intervals are preserved, while other
numeric intervals are converted to `Float64`. Calling `Clock(; phase)`
leaves `dt` as `nothing`, allowing downstream tooling to infer the interval when
possible.
"""
Clock(dt::Union{<:Rational, Float64}; phase = 0.0) = PeriodicClock(dt, phase)
Clock(dt; phase = 0.0) = PeriodicClock(convert(Float64, dt), phase)
Clock(; phase = 0.0) = PeriodicClock(nothing, phase)

"""
    isclock(clock)

Return `true` when `clock` is a periodic sampled clock.

This legacy trait currently recognizes [`PeriodicClock`](@ref) values only. Use
[`iscontinuous`](@ref), [`issolverstepclock`](@ref), and
[`is_discrete_time_domain`](@ref) for the broader clock-family predicates.
"""
isclock(@nospecialize(clk)) = clk isa PeriodicClock

"""
    issolverstepclock(clock)

Return `true` if `clock` is a [`SolverStepClock`](@ref).
"""
issolverstepclock(@nospecialize(clk)) = clk isa SolverStepClock

"""
    iscontinuous(clock)

Return `true` if `clock` is a [`ContinuousClock`](@ref).
"""
iscontinuous(@nospecialize(clk)) = clk isa ContinuousClock

"""
    iseventclock(clock)

Return `true` if `clock` is an [`EventClock`](@ref).
"""
iseventclock(@nospecialize(clk)) = clk isa EventClock

"""
    is_discrete_time_domain(clock)

Return `true` when `clock` represents a discrete time domain.

`nothing` is treated as not discrete. Any clock that is not continuous is treated
as discrete, including periodic, solver-step, and event clocks.
"""
is_discrete_time_domain(::Nothing) = false
is_discrete_time_domain(@nospecialize(clk)) = !iscontinuous(clk)

# public
"""
    first_clock_tick_time(clock, t0)

Return the first tick time of a discrete clock in a simulation that starts at `t0`.

A [`PeriodicClock`](@ref) ticks at `t0 + phase + k * dt` for integers `k ≥ 0`, so
its first tick is at `t0 + phase`, also when `dt` is `nothing`. When `dt` is
rational, the tick time `t0 + phase + k * dt` is computed in exact arithmetic and
rounded once to the nearest value of the time type. For
[`SolverStepClock`](@ref), the first tick is `t0`. Continuous and event clocks do
not have a generic first tick time and throw an error.
"""
first_clock_tick_time(c::PeriodicClock, t0) = _periodic_tick_time(c, t0, 0)

const _ExactReal = Union{Integer, Rational, AbstractFloat}
_exact(x::_ExactReal) = Rational{BigInt}(x)
function _exact_ticks(::Type{T}, ::Type{Ph}, ::Type{D}) where {T, Ph, D}
    return D <: Rational && Ph <: _ExactReal && T <: _ExactReal
end

# Nearest value of `S` to `x`, ties to even, computed with integer arithmetic.
# `Float64(::Rational{BigInt})` and `BigFloat(::Rational{BigInt})` round twice.
function _round_exact(
        ::Type{S}, x::Rational{BigInt}
    ) where {S <: Union{Float16, Float32, Float64, BigFloat}}
    iszero(x) && return zero(S)
    # an infinite tick time, from an infinite phase or period
    iszero(denominator(x)) && return convert(S, x)
    n, d = abs(numerator(x)), denominator(x)
    # 2^e <= n/d < 2^(e+1)
    e = ndigits(n; base = 2) - ndigits(d; base = 2)
    (e >= 0 ? n < d << e : n << -e < d) && (e -= 1)
    # exponent of the unit in the last place, limited to that of subnormal numbers
    emin = S === BigFloat ? e : exponent(floatmin(S))
    shift = max(e, emin) - (precision(S) - 1)
    n, d = shift <= 0 ? (n << -shift, d) : (n, d << shift)
    q = div(n, d, RoundNearest)
    return copysign(ldexp(S(q), shift), S(sign(x)))
end
_round_exact(::Type{S}, x) where {S} = convert(S, x)

const _IEEEFloat = Union{Float16, Float32, Float64}

# Exact schedule of a rational period. When `origin = a / den` and `period = b / den`
# with `Int64` numerators and a denominator that is exactly representable in the time
# type `T`, a tick `(a + k * b) / den` whose numerator is exactly representable in
# `T` is computed by one floating-point division, which rounds it correctly. `den` is
# zero when this does not apply.
struct _RationalSchedule{T}
    origin::Rational{BigInt}
    period::Rational{BigInt}
    first::T
    a::Int64
    b::Int64
    den::T
end

function _RationalSchedule{T}(origin, period, first) where {T}
    a, b, den = zero(Int64), zero(Int64), zero(T)
    if T <: _IEEEFloat && !iszero(denominator(origin)) && !iszero(denominator(period))
        d = lcm(denominator(origin), denominator(period))
        an = numerator(origin) * div(d, denominator(origin))
        bn = numerator(period) * div(d, denominator(period))
        if d <= _float_integer_limit(T) && typemin(Int64) <= an <= typemax(Int64) &&
                typemin(Int64) <= bn <= typemax(Int64)
            a, b, den = Int64(an), Int64(bn), T(d)
        end
    end
    return _RationalSchedule{T}(origin, period, first, a, b, den)
end

# Integers of magnitude up to this limit are exactly representable in `T`.
_float_integer_limit(::Type{T}) where {T} = Int64(1) << precision(T)

# public
"""
    periodic_schedule(T, t0, phase, dt)

Prepare the tick times of a periodic schedule with period `dt` and phase `phase` in
a simulation that starts at `t0` and has the time type `T`. The tick with index
`k ≥ 0` is at `t0 + phase + k * dt` and is returned by
[`periodic_tick_time`](@ref). This schedule is shared by `PeriodicCallback` of
DiffEqCallbacks.jl and [`canonicalize_indexed_clock`](@ref), such that indexed
clock ticks are equal to the times at which the callback fires.

When `dt` is rational and `T`, `t0` and `phase` are integers, rationals or
floating-point numbers, the tick times are computed in `Rational{BigInt}`, with
floating-point values converted exactly, and rounded once to the nearest value of
`T`. Ticks of different schedules that coincide mathematically are then equal.
For `Float16`, `Float32` and `Float64`, a tick `(a + k * b) / d` with integer
numerators and a common denominator that are exactly representable in `T` is
computed by one floating-point division, without `BigInt` arithmetic.
Otherwise `t0 + phase` is computed in the promoted type of `T`, `t0` and `phase`
and converted to the promoted type of `dt` and `T`, and the tick is
`convert(T, (t0 + phase) + k * dt)`. When `phase` is zero and `t0` is of type `T`,
the first tick is `t0`. The type of the returned schedule is
[`periodic_schedule_type(T, typeof(phase), typeof(dt))`](@ref periodic_schedule_type).
"""
function periodic_schedule(::Type{T}, t0, phase, dt) where {T}
    S = periodic_schedule_type(T, typeof(phase), typeof(dt))
    return if _exact_ticks(T, typeof(phase), typeof(dt))
        origin = _exact(t0) + _exact(phase)
        S(origin, _exact(dt), iszero(phase) && t0 isa T ? t0 : _round_exact(T, origin))
    else
        O = fieldtype(S, 1)
        P = promote_type(T, typeof(t0), typeof(phase))
        origin = convert(O, convert(P, t0) + convert(P, phase))
        S((origin, dt, iszero(phase) ? convert(T, t0) : convert(T, origin)))
    end
end

# public
"""
    periodic_schedule_type(T, Ph, D)

Return the type of [`periodic_schedule`](@ref) for the time type `T`, the phase
type `Ph` and the period type `D`.
"""
function periodic_schedule_type(::Type{T}, ::Type{Ph}, ::Type{D}) where {T, Ph, D}
    return _exact_ticks(T, Ph, D) ? _RationalSchedule{T} : Tuple{promote_type(D, T), D, T}
end

# public
"""
    periodic_tick_time(T, schedule, k)

Return the tick with index `k ≥ 0` of a [`periodic_schedule`](@ref) as a value of
the time type `T`.
"""
function periodic_tick_time(::Type{T}, schedule, k) where {T}
    origin, period, first = schedule
    return iszero(k) ? convert(T, first) : _round_exact(T, origin + k * period)
end

function periodic_tick_time(::Type{T}, s::_RationalSchedule, k) where {T}
    iszero(k) && return convert(T, s.first)
    if T <: _IEEEFloat && s.den isa T && !iszero(s.den) && k isa Union{Int32, Int64}
        n = Int128(k) * s.b + s.a
        limit = _float_integer_limit(T)
        -limit <= n <= limit && return T(Int64(n)) / s.den
    end
    return _round_exact(T, s.origin + k * s.period)
end

# Tick with index `k ≥ 0` of a periodic clock. A clock with zero phase ticks at `t0`
# itself. A clock without period has only a first tick, at `t0 + phase`.
function _periodic_tick_time(c::PeriodicClock, t0, k, ::Type{T} = typeof(float(t0))) where {T}
    dt = c.dt
    if dt === nothing
        k == 0 || throw(ArgumentError("the tick times of $c with index > 1 are undefined, since its period is not set"))
        dt = 0 // 1
    end
    return periodic_tick_time(T, periodic_schedule(T, t0, c.phase, dt), k)
end

first_clock_tick_time(::SolverStepClock, t0) = t0
first_clock_tick_time(::ContinuousClock, _) = error("ContinuousClock() is not a discrete clock")
first_clock_tick_time(::EventClock, _) = error("Event clocks do not have a defined first tick time.")
function first_clock_tick_time(c::TimeDomain, _)
    error("Unimplemented for clock $c")
end

# public
"""
    $(TYPEDEF)

A struct representing the operation of indexing a clock to obtain a subset of the time
points at which it ticked. The actual list of time points depends on the tick instances
on which the clock was ticking, and can be obtained via `canonicalize_indexed_clock`
by providing a timeseries solution object.

For example, `IndexedClock(PeriodicClock(0.1), 3)` refers to the third time that
`PeriodicClock(0.1)` ticked. If the simulation started at `t = 0`, then this would be
`t = 0.2`. Similarly, `IndexedClock(PeriodicClock(0.1), [1, 5])` refers to `t = 0.0`
and `t = 0.4` in this context.

# Fields

$(TYPEDFIELDS)
"""
struct IndexedClock{C <: AbstractClock, I}
    """
    The clock being indexed. A subtype of `SciMLBase.AbstractClock`
    """
    clock::C
    """
    The subset of indexes being referred to. This can be an integer, an array of integers,
    a range or `Colon()` to refer to all the points that the clock ticked.
    """
    idx::I
end

"""
    Base.getindex(clock::AbstractClock, idx) -> IndexedClock

Select one or more tick indices from `clock` without resolving them to times.

# Arguments

- `clock`: A SciML clock whose ticks will be selected.
- `idx`: An integer, integer collection, range, or `Colon()` selector.

# Returns

- [`IndexedClock`](@ref): A lazy clock/index pair. A solution resolves the pair to
  concrete independent-variable values when it is interpolated.

# Example

```julia
indexed_clock = Clock(0.1)[2:4]
indexed_clock.idx
```
"""
Base.getindex(c::AbstractClock, idx) = IndexedClock(c, idx)

# public
"""
    $(TYPEDSIGNATURES)

Convert an indexed clock reference into concrete independent-variable values
for a saved time-series solution.

`IndexedClock` stores a clock and one or more tick indices, but the actual tick
times depend on the solve. Periodic clocks are reconstructed from the problem
start time, tick interval and phase (the clock ticks at
`tspan[1] + phase + (idx - 1) * dt`), solver-step clocks read the matching discrete
time series stored on the solution, and continuous clocks index directly into
`sol.t`. Unsupported clock types throw an error.
"""
function canonicalize_indexed_clock(ic::IndexedClock, sol::AbstractTimeseriesSolution)
    c = ic.clock
    return if c isa PeriodicClock
        T = eltype(sol.t)
        _periodic_tick_time.(Ref(c), sol.prob.tspan[1], ic.idx .- 1, T <: Integer ? float(T) : T)
    elseif c isa SolverStepClock
        ssc_idx = findfirst(eachindex(sol.discretes)) do i
            !isa(sol.discretes[i].t, AbstractRange)
        end
        sol.discretes[ssc_idx].t[ic.idx]
    elseif c isa ContinuousClock
        sol.t[ic.idx]
    else
        error("Unimplemented for clock $c")
    end
end
