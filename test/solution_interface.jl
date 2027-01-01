using Test, SciMLBase
using ConstructionBase: setproperties
using LinearAlgebra
using RecursiveArrayTools: DiffEqArray
using StaticArrays
import SymbolicIndexingInterface
using SymbolicIndexingInterface:
    ParameterTimeseriesCollection, ParameterTimeseriesIndex, SymbolCache, Timeseries,
    get_parameter_timeseries_collection,
    is_observed, is_parameter_timeseries, is_variable

struct ConvertibleRetcode
    value::ReturnCode.T
end

Base.convert(::Type{ReturnCode.T}, retcode::ConvertibleRetcode) = retcode.value

@testset "getindex" begin
    u = rand(1)
    @test SciMLBase.build_linear_solution(nothing, u, zeros(1), nothing)[] == u[]
end

@testset "Saved state positions and time selections" begin
    f = ODEFunction((u, p, t) -> u; sys = SymbolCache([:x, :y], [], :t))
    states = [[1.0, 9.0], [3.0, 6.0], [5.0, 4.0]]
    prob = ODEProblem(f, first(states), (0.0, 1.0))
    for selection in ([1], [1, 2], [2, 1], [2, 1, 2], [1, 1])
        idxs, ss = @inferred SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        @test idxs == selection
        @test SciMLBase.get_saved_state_idxs(ss) == selection
        @test ss.state_map == Dict(idx => i for (i, idx) in enumerate(selection))
        recovered = SciMLBase.get_saved_state_idxs(ss)
        empty!(recovered)
        @test SciMLBase.get_saved_state_idxs(ss) == selection
        sol = SciMLBase.build_solution(
            prob, nothing, [0.0, 0.5, 1.0], [u[idxs] for u in states]; saved_subsystem = ss
        )
        @test sol[:x, 1] == 1.0
        @test sol[:x, 1:1] == [1.0]
        @test sol[:x, 1:3] == [1.0, 3.0, 5.0]
        @test sol[:x, [3, 1, 3]] == [5.0, 1.0, 5.0]
        @test sol[:x, Bool[true, false, true]] == [1.0, 5.0]
        @test isempty(sol[:x, Int[]])
        @test_throws BoundsError sol[:x, [1, 4]]
        @test SymbolicIndexingInterface.state_values(sol, 3:-1:1) ==
            [SymbolicIndexingInterface.state_values(sol, i) for i in 3:-1:1]
        if 2 in selection
            @test sol[:y, [2, 1]] == [6.0, 9.0]
        end
    end
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, Int[])
    sol = SciMLBase.build_solution(prob, nothing, [0.0], [Float64[]]; saved_subsystem = ss)
    restored = SymbolicIndexingInterface.state_values(sol, 1)
    @test restored == prob.u0
    @test restored !== prob.u0
    @test_throws BoundsError SymbolicIndexingInterface.state_values(sol, 2)

    empty_f = ODEFunction((u, p, t) -> nothing; sys = SymbolCache(Symbol[], Symbol[], :t))
    stateless = ODEProblem(empty_f, nothing, (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(stateless, Int[])
    sol = SciMLBase.build_solution(stateless, nothing, [0.0], [Float64[]]; saved_subsystem = ss)
    @test SymbolicIndexingInterface.state_values(sol, 1) === nothing
end

@testset "Repeated symbolic states preserve each position" begin
    f = ODEFunction((u, p, t) -> u; sys = SymbolCache([:x, :y, :z], [], :t))
    prob = ODEProblem(f, [1.0, 9.0, 8.0], (0.0, 1.0))
    for (symbols, indices) in (
            ([:x, :x], [1, 1]), ([:x, :x, :y], [1, 1, 2]),
            ([:y, :x, :y, :x], [2, 1, 2, 1]),
        )
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, symbols)
        @test idxs == indices
        @test SciMLBase.get_saved_state_idxs(ss) == indices
        sol = SciMLBase.build_solution(
            prob, nothing, [0.0], [prob.u0[idxs]]; saved_subsystem = ss
        )
        @test sol[:x, 1] == 1.0
    end
end

struct TaggedSample <: AbstractVector{Float64}
    data::Vector{Float64}
    tag::Symbol
end
Base.size(u::TaggedSample) = size(u.data)
Base.getindex(u::TaggedSample, i::Int) = u.data[i]
Base.copy(u::TaggedSample) = copy(u.data)

function SymbolicIndexingInterface.remake_buffer(sys, original::TaggedSample, idxs, vals)
    updated = copy(original)
    updated[idxs] = vals
    return TaggedSample(updated, original.tag)
end

@testset "Parameter-only solutions retain custom state metadata" begin
    initial = TaggedSample([1.0, 3.0], :sample)
    f = ODEFunction((u, p, t) -> u; sys = SymbolCache([:x, :y], [], :t))
    prob = ODEProblem(f, initial, (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, Int[])
    sol = SciMLBase.build_solution(prob, nothing, [0.0], [Float64[]]; saved_subsystem = ss)
    value = SymbolicIndexingInterface.state_values(sol, 1)
    @test value == initial
    @test value isa TaggedSample && value.tag === :sample
end

struct NumberedClocks{S}
    cache::S
end
SymbolicIndexingInterface.symbolic_container(sys::NumberedClocks) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(::NumberedClocks, p, tspan)
    event = DiffEqArray([[7.0]], [first(tspan)])
    internal = DiffEqArray([[13.0]], [first(tspan)])
    return ParameterTimeseriesCollection((; event, internal), copy(p))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::NumberedClocks, ps, update::Pair{Int}
    )
    ps[first(update)] = only(last(update))
    return ps
end

@testset "Unlabelled clock in a positional provider" begin
    timeseries_parameters = Dict(:p => SymbolicIndexingInterface.ParameterTimeseriesIndex(1, 1))
    provider = NumberedClocks(SymbolCache([:x], [:p], :t; timeseries_parameters))
    f = ODEFunction((u, p, t) -> u; sys = provider)
    prob = ODEProblem(f, [1.0], (0.0, 1.0), zeros(2))
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[1.0], [1.0]])
    @test sol([0.0]; idxs = :p).u == [7.0]
end

struct EventsOnly end
function SciMLBase.create_parameter_timeseries_collection(::EventsOnly, ps, tspan)
    event = DiffEqArray([[1.0]], [first(tspan)])
    other = DiffEqArray([[2.0]], [first(tspan)])
    return ParameterTimeseriesCollection((; event, other), copy(ps))
end

struct ForwardedEvents
    inner::EventsOnly
end
SymbolicIndexingInterface.symbolic_container(sys::ForwardedEvents) = sys.inner

@testset "Named history without an index provider" begin
    clock = SymbolicIndexingInterface.ParameterTimeseriesIndex(:event, 1)
    ss = SciMLBase.SavedSubsystem(
        Dict(2 => 1), Dict(clock => clock), nothing, Set([:event]), nothing, nothing, nothing
    )
    sys = SciMLBase.SavedSubsystemWithFallback(ss, EventsOnly())
    history = SciMLBase.create_parameter_timeseries_collection(sys, [1.0], (0.0, 1.0))
    @test history[clock] == [1.0]
    @test history[(:other, :event)] == (other = history[:other], event = history[:event])
    # A provider without symbolic parameters cannot update a clock that was not saved.
    @test SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        sys, [1.0], :other => [2.0]
    ) == [1.0]

    f = ODEFunction((u, p, t) -> u; sys = ForwardedEvents(EventsOnly()))
    prob = ODEProblem(f, [1.0], (0.0, 1.0), [1.0])
    sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [[1.0], [1.0]])
    clocks = SymbolicIndexingInterface.get_parameter_timeseries_collection(sol)
    @test clocks[clock] == [1.0]
    @test clocks[[:other, :event]] == (other = clocks[:other], event = clocks[:event])
    @test clocks[:] == (event = clocks[:event], other = clocks[:other])
end

struct ClockBuffers{T}
    data::T
end
# The provider lists the clocks in a different order than it iterates the buffers.
Base.eachindex(b::ClockBuffers) = reverse(keys(b.data))
Base.length(b::ClockBuffers) = length(b.data)
Base.iterate(b::ClockBuffers, args...) = iterate(b.data, args...)
Base.getindex(b::ClockBuffers, id::Symbol) = b.data[id]

struct DictionaryClocks{T}
    data::T
end
Base.eachindex(b::DictionaryClocks) = keys(b.data)
Base.length(b::DictionaryClocks) = length(b.data)
Base.iterate(b::DictionaryClocks, args...) = iterate(values(b.data), args...)
Base.getindex(b::DictionaryClocks, id) = b.data[id]
dictionary_clocks(b) = DictionaryClocks(Dict(1 => b.event, 2 => b.other))

struct NamedClockProvider{T, F}
    cache::T
    wrap::F
end
SymbolicIndexingInterface.symbolic_container(sys::NamedClockProvider) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(sys::NamedClockProvider, ps, tspan)
    event = DiffEqArray([[7.0]], [first(tspan)])
    other = DiffEqArray([[11.0, 12.0]], [first(tspan)])
    return ParameterTimeseriesCollection(sys.wrap((event = event, other = other)), copy(ps))
end
SciMLBase.get_saveable_values(::NamedClockProvider, ps, id) = id in (:event, 1) ? ps[1:1] : ps[2:3]
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::NamedClockProvider, ps, args::Pair...
    )
    for (id, value) in args
        if id in (:event, 1)
            ps[1] = only(value)
        else
            ps[2:3] = value
        end
    end
    return ps
end

@testset "A positional clock is inactive on this span" for id in (1, :event)
    clocks = Dict(
        :p => SymbolicIndexingInterface.ParameterTimeseriesIndex(id, 1),
        :q => SymbolicIndexingInterface.ParameterTimeseriesIndex(2, 1)
    )
    sys = NamedClockProvider(
        SymbolCache([:x, :y], [:p, :q], :t; timeseries_parameters = clocks),
        buffers -> (; buffers.event)
    )
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), zeros(2))
    for saved in (nothing, [2], [:y, :p])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
        states = saved === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
        sol = SciMLBase.build_solution(prob, nothing, [1.0, 2.0], states; saved_subsystem = ss)
        @test sol(1.0; idxs = :p) == 7.0
        @test sol([1.0]; idxs = :p).u == [7.0]
    end
end

@testset "Only the later clock has a buffer on this span" for (a, b) in ((1, 2), (:event, 2))
    clocks = Dict(
        :p => SymbolicIndexingInterface.ParameterTimeseriesIndex(a, 1),
        :q => SymbolicIndexingInterface.ParameterTimeseriesIndex(b, 1)
    )
    sys = NamedClockProvider(
        SymbolCache([:x, :y], [:p, :q], :t; timeseries_parameters = clocks),
        buffers -> (; buffers.other)
    )
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), zeros(3))
    for saved in (nothing, [2], [:y, :q])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
        states = saved === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
        sol = SciMLBase.build_solution(prob, nothing, [1.0, 2.0], states; saved_subsystem = ss)
        @test collect(eachindex(SciMLBase.interpolation_history(sol))) == [:other]
        @test sol(1.0; idxs = :p) == 0.0
        @test sol(1.0; idxs = :q) == 11.0
    end
end

# Only one of the two clocks has a buffer on this span, so the field name
# is the only hint to the clock it belongs to.
struct PairedClocks{S, F}
    cache::S
    active::Symbol
    update::F
end
SymbolicIndexingInterface.symbolic_container(sys::PairedClocks) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(sys::PairedClocks, ps, tspan)
    values = sys.active === :event ? [7.0, 8.0] : [11.0, 12.0]
    buffer = DiffEqArray([values], [first(tspan)])
    cache = ps isa Vector ? copy(ps) : ps
    return ParameterTimeseriesCollection(NamedTuple{(sys.active,)}((buffer,)), cache)
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        sys::PairedClocks, ps, args::Pair...
    )
    for (id, value) in args
        ps = sys.update(ps, id, value)
    end
    return ps
end

function paired_clock_solution(update, ps, saved, active = :event)
    PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
    clocks = Dict(:p => PTI(1, 1), :p2 => PTI(1, 2), :q => PTI(2, 1), :r => PTI(2, 2))
    cache = SymbolCache([:x, :y], [:p, :p2, :q, :r], :t; timeseries_parameters = clocks)
    f = ODEFunction((u, p, t) -> u; sys = PairedClocks(cache, active, update))
    prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), ps)
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
    return SciMLBase.build_solution(prob, nothing, [1.0, 2.0], [[4.0], [5.0]]; saved_subsystem = ss)
end

@testset "Unsaved parameters stay out of a history without a buffer for every clock" for (active, saved, expected) in (
        (:event, [:y], [0.0, 0.0, 0.0, 0.0]),
        (:event, [:y, :p], [0.0, 0.0, 0.0, 0.0]),
        (:event, [:y, :p, :p2], [7.0, 8.0, 0.0, 0.0]),
        (:event, [:y, :p, :p2, :q], [7.0, 8.0, 0.0, 0.0]),
        (:event, [:y, :p, :q, :r], [0.0, 0.0, 0.0, 0.0]),
        (:event, [:y, :q, :r], [0.0, 0.0, 0.0, 0.0]),
        (:other, [:y], [0.0, 0.0, 0.0, 0.0]),
        (:other, [:y, :q], [0.0, 0.0, 0.0, 0.0]),
        (:other, [:y, :q, :r], [0.0, 0.0, 11.0, 12.0]),
        (:other, [:y, :p, :q, :r], [0.0, 0.0, 11.0, 12.0]),
        (:other, [:y, :p, :p2, :q], [0.0, 0.0, 0.0, 0.0]),
    )
    sol = paired_clock_solution(zeros(4), saved, active) do ps, id, value
        id in (:event, 1) ? (ps[1:2] = value) : (ps[3:4] = value)
        return ps
    end
    @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 1.0) == expected
    for (i, name) in enumerate((:p, :p2, :q, :r))
        @test sol(1.0; idxs = name) == expected[i]
        @test sol([1.0]; idxs = name).u == [expected[i]]
    end
    @test sol(1.0; idxs = :(r + 1)) == expected[4] + 1
    @test sol([1.0]; idxs = :(r + 1)).u == [expected[4] + 1]
    stored = SymbolicIndexingInterface.parameter_values(sol.discretes)
    for (i, name) in enumerate((:p, :p2, :q, :r))
        name in saved || @test stored[i] == 0.0
    end
end

mutable struct ReadOnlyClockParams{N}
    data::NTuple{N, Float64}
end
SymbolicIndexingInterface.parameter_values(p::ReadOnlyClockParams) = p.data
function SymbolicIndexingInterface.parameter_values(
        p::@NamedTuple{event::ReadOnlyClockParams{2}, other::ReadOnlyClockParams{2}}
    )
    return (p.event.data..., p.other.data...)
end
named_clock_params(p) = (event = ReadOnlyClockParams(p[1:2]), other = ReadOnlyClockParams(p[3:4]))

@testset "Unplaced clock replay" begin
    initial = (1.0, 2.0, 3.0, 4.0)
    @testset "Functional updates" for make in (SVector{4}, identity, named_clock_params, ReadOnlyClockParams),
            saved in ([:y, :p, :p2], [:y, :q, :r])
        sol = paired_clock_solution(make(initial), saved) do ps, id, value
            p = SymbolicIndexingInterface.parameter_values(ps)
            return make((value..., p[3], p[4]))
        end
        expected = :p in saved ? (7.0, 8.0, 3.0, 4.0) : initial
        updated = SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 1.0)
        @test updated isa typeof(sol.prob.p)
        @test Tuple(SymbolicIndexingInterface.parameter_values(updated)) == expected
        for (i, name) in enumerate((:p, :p2, :q, :r))
            @test sol(1.0; idxs = name) == expected[i]
            @test sol([1.0]; idxs = name).u == [expected[i]]
        end
    end

    @testset "A buffer spanning saved and unsaved clocks" begin
        for saved in ([:y, :p, :p2], [:y, :p, :p2, :q])
            sol = paired_clock_solution(initial, saved) do ps, id, value
                return (value..., 11.0, 12.0)
            end
            @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 1.0) == (7.0, 8.0, 3.0, 4.0)
        end
    end

    @testset "Unrelated large parameter is not copied per sample" begin
        PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
        clocks = Dict(:p => PTI(1, 1), :p2 => PTI(1, 2), :q => PTI(2, 1), :r => PTI(2, 2))
        cache = SymbolCache([:x, :y], [:p, :p2, :q, :r, :extra], :t; timeseries_parameters = clocks)
        update = (params, id, value) -> begin
            if id in (:event, 1)
                for (i, x) in enumerate(value)
                    params[i] .= (x, x + 0.5)
                end
            end
            return params
        end
        f = ODEFunction((u, p, t) -> u; sys = PairedClocks(cache, :event, update))
        times = fill(1.0, 16)
        allocs = Int[]
        for n in (2, 1_000_000)
            ps = [[1.0, 1.5], [2.0, 2.5], [3.0, 3.5], [4.0, 4.5], zeros(n)]
            aliases = copy(ps)
            prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), ps)
            _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:y, :p, :p2])
            sol = SciMLBase.build_solution(prob, nothing, [1.0, 2.0], [[4.0], [5.0]]; saved_subsystem = ss)
            cache_ps = SymbolicIndexingInterface.parameter_values(sol.discretes)
            res = sol(times; idxs = :p)
            @test res.u == fill([7.0, 7.5], 16)
            @test all(i -> sol.prob.p[i] === cache_ps[i] === aliases[i], eachindex(ps))
            push!(allocs, @allocated sol(times; idxs = :p))
        end
        @test allocs[2] - allocs[1] < 1_000_000
    end

    @testset "Shallow parameter cache" for (saved, fail) in (
            ([:y, :q, :r], false), ([:y, :p, :p2], false), ([:y, :q, :r], true),
        )
        ps = [[x, x + 0.5] for x in initial]
        aliases = copy(ps)
        original = deepcopy(ps)
        sol = paired_clock_solution(ps, saved) do params, id, value
            for (i, x) in enumerate(value)
                params[i] .= (x, x + 0.5)
            end
            fail && throw(ArgumentError("invalid event"))
            return params
        end
        cache = SymbolicIndexingInterface.parameter_values(sol.discretes)
        if fail
            @test_throws ArgumentError sol([1.0]; idxs = :q)
        else
            @test sol([1.0]; idxs = :q).u == [[3.0, 3.5]]
            updated = SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 1.0)
            if :p in saved
                @test updated[1] == [7.0, 7.5]
                @test updated[3] === aliases[3]
            else
                @test updated[1] === aliases[1]
            end
        end
        @test sol.prob.p == cache == aliases == original
        @test SymbolicIndexingInterface.parameter_values(sol.discretes) === cache
        @test all(i -> sol.prob.p[i] === cache[i] === aliases[i], eachindex(ps))
    end
end

struct PositionalClocks{S}
    cache::S
end
SymbolicIndexingInterface.symbolic_container(sys::PositionalClocks) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(::PositionalClocks, ps, tspan)
    event = DiffEqArray([[7.0]], [first(tspan)])
    return ParameterTimeseriesCollection((; event), copy(ps))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::PositionalClocks, ps, update::Pair{Int}
    )
    ps[first(update)] = only(last(update))
    return ps
end

@testset "A later positional clock has no buffer" begin
    PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
    clocks = Dict(:p => PTI(1, 1), :q => PTI(2, 1))
    cache = SymbolCache([:x, :y], [:p, :q], :t; timeseries_parameters = clocks)
    f = ODEFunction((u, p, t) -> u; sys = PositionalClocks(cache))
    prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), zeros(2))
    for saved in (nothing, [2], [:y, :p])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
        states = saved === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
        sol = SciMLBase.build_solution(prob, nothing, [1.0, 2.0], states; saved_subsystem = ss)
        @test sol(1.0; idxs = :p) == 7.0
        @test sol([1.0]; idxs = :p).u == [7.0]
        @test sol(1.0; idxs = :q) == 0.0
    end
end

@testset "Generic Pair positional callback receives integer clock keys" begin
    for (saved, expected_p, expected_q) in (
            ([:y, :p, :p2], 7.0, 3.0),
            ([:y, :q, :r], 1.0, 3.0),
        )
        seen = Any[]
        sol = paired_clock_solution([1.0, 2.0, 3.0, 4.0], saved, :event) do ps, id, value
            i = 2 * id - 1
            push!(seen, id)
            ps[i:(i + 1)] = value
            return ps
        end
        @test sol(1.0; idxs = :p) == expected_p
        @test sol([1.0]; idxs = :p).u == [expected_p]
        @test sol(1.0; idxs = :q) == expected_q
        @test sol([1.0]; idxs = :q).u == [expected_q]
        @test !isempty(seen) && all(x -> x isa Integer, seen)
    end
end

struct PositionalNestedClocks{S}
    cache::S
end
SymbolicIndexingInterface.symbolic_container(sys::PositionalNestedClocks) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(::PositionalNestedClocks, ps, tspan)
    event = DiffEqArray([[7.0, 8.0]], [first(tspan)])
    return ParameterTimeseriesCollection((; event), copy(ps))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::PositionalNestedClocks, ps, update::Pair{Int}
    )
    if first(update) == 1
        for (i, x) in enumerate(last(update))
            ps[i] .= (x, x + 0.5)
        end
    end
    return ps
end

@testset "Positional provider skips copying unsaved large clock slots" begin
    PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
    clocks = Dict(:p => PTI(1, 1), :p2 => PTI(1, 2), :q => PTI(2, 1))
    cache = SymbolCache([:x, :y], [:p, :p2, :q], :t; timeseries_parameters = clocks)
    f = ODEFunction((u, p, t) -> u; sys = PositionalNestedClocks(cache))
    times = fill(1.0, 16)
    allocs = Int[]
    for n in (2, 1_000_000)
        ps = [[1.0, 1.5], [2.0, 2.5], zeros(n)]
        prob = ODEProblem(f, [3.0, 4.0], (1.0, 2.0), ps)
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:y, :p, :p2])
        sol = SciMLBase.build_solution(prob, nothing, [1.0, 2.0], [[4.0], [5.0]]; saved_subsystem = ss)
        res = sol(times; idxs = :p)
        @test res.u == fill([7.0, 7.5], 16)
        push!(allocs, @allocated sol(times; idxs = :p))
    end
    @test allocs[2] - allocs[1] < 1_000_000
end

struct SwapClockProvider{T, F}
    cache::T
    wrap::F
end
SymbolicIndexingInterface.symbolic_container(sys::SwapClockProvider) = sys.cache
function SciMLBase.create_parameter_timeseries_collection(sys::SwapClockProvider, ps, tspan)
    event = DiffEqArray([[7.0]], [first(tspan)])
    other = DiffEqArray([[11.0]], [first(tspan)])
    return ParameterTimeseriesCollection(sys.wrap((event = event, other = other)), copy(ps))
end
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::SwapClockProvider, ps, args::Pair...
    )
    for (id, value) in args
        if id in (:event, 1)
            ps[1] = only(value)
        else
            ps[2] = only(value)
        end
    end
    return ps
end

@testset "Reversed NamedTuple order preserves numbered clock values" begin
    PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
    clocks = Dict(:p => PTI(1, 1), :q => PTI(2, 1))
    for wrap in (b -> (event = b.event, other = b.other), b -> (other = b.other, event = b.event))
        sys = SwapClockProvider(
            SymbolCache([:x, :y], [:p, :q], :t; timeseries_parameters = clocks), wrap
        )
        f = ODEFunction((u, p, t) -> u; sys)
        prob = ODEProblem(f, [3.0, 4.0], (0.0, 1.0), zeros(2))
        for saved in (nothing, [2])
            _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
            states = saved === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
            sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], states; saved_subsystem = ss)
            @test sol(0.0; idxs = :p) == 7.0
            @test sol(0.0; idxs = :q) == 11.0
            @test sol([0.0]; idxs = :p).u == [7.0]
            @test sol([0.0]; idxs = :q).u == [11.0]
            @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 0.0) == [7.0, 11.0]
        end
    end
end

# These problems provide their symbols through symbolic_container. The
# first has no function field, and the second differs from its function.
struct NoFProblem{S} <: SciMLBase.AbstractODEProblem{Vector{Float64}, Float64, false}
    sys::S
end
SymbolicIndexingInterface.symbolic_container(p::NoFProblem) = p.sys
struct OverridingProblem{S, F} <: SciMLBase.AbstractODEProblem{Vector{Float64}, Float64, false}
    sys::S
    f::F
end
SymbolicIndexingInterface.symbolic_container(p::OverridingProblem) = p.sys

struct NoFSolution{P, D, I} <: SciMLBase.AbstractODESolution{Float64, 2, Vector{Vector{Float64}}}
    prob::P
    discretes::D
    interp::I
    dense::Bool
end
SymbolicIndexingInterface.is_parameter_timeseries(::Type{<:NoFSolution}) = SymbolicIndexingInterface.Timeseries()
SymbolicIndexingInterface.get_parameter_timeseries_collection(s::NoFSolution) = s.discretes
SymbolicIndexingInterface.parameter_values(s::NoFSolution) = SymbolicIndexingInterface.parameter_values(s.discretes)
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::NoFSolution, ps, args::Pair...
    )
    for (_, value) in args
        ps[1] = only(value)
    end
    return ps
end

@testset "Named history of a problem without an f field" begin
    PTI = SymbolicIndexingInterface.ParameterTimeseriesIndex
    named = SymbolCache([:x], [:p], :t; timeseries_parameters = Dict(:p => PTI(:event, 1)))
    history = ParameterTimeseriesCollection((event = DiffEqArray([[7.0]], [0.0]),), [0.0])
    interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[3.0], [4.0]])
    sol = NoFSolution(NoFProblem(named), history, interp, true)
    @test !hasfield(typeof(sol.prob), :f)
    @test sol(0.0; idxs = :p) == 7.0
    @test sol([0.0]; idxs = :p).u == [7.0]
    @test collect(eachindex(SciMLBase.interpolation_history(sol))) == [:event]

    # The provider of the problem wins over the one stored in its function.
    numbered = SymbolCache([:x], [:p], :t; timeseries_parameters = Dict(:p => PTI(2, 1)))
    f = ODEFunction((u, p, t) -> u; sys = numbered)
    sol = NoFSolution(OverridingProblem(named, f), history, interp, true)
    ids = eachindex(SciMLBase.interpolation_history(sol))
    @test all(id -> id isa Symbol, ids)
    @test sol(0.0; idxs = :p) == 7.0
    @test sol([0.0]; idxs = :p).u == [7.0]
end

struct ForwardedProblem{P, D} <: SciMLBase.AbstractODESolution{Float64, 2, Vector{Vector{Float64}}}
    wrapped::P
    discretes::D
end
Base.getproperty(s::ForwardedProblem, k::Symbol) = k === :prob ? getfield(s, :wrapped) : getfield(s, k)
SymbolicIndexingInterface.get_parameter_timeseries_collection(s::ForwardedProblem) = s.discretes

# These two solutions provide the SII interface directly. One has no
# problem and the other delegates indexing to a different provider.
struct NamedODESolution{D, S, I} <: SciMLBase.AbstractODESolution{Float64, 2, Vector{Vector{Float64}}}
    discretes::D
    sys::S
    interp::I
end
struct NamedRODESolution{D, S, I} <: SciMLBase.AbstractRODESolution{Float64, 2, Vector{Vector{Float64}}}
    discretes::D
    sys::S
    interp::I
    prob::Nothing
end
const NamedSolution = Union{NamedODESolution, NamedRODESolution}
SymbolicIndexingInterface.is_parameter_timeseries(::Type{<:NamedSolution}) = SymbolicIndexingInterface.Timeseries()
SymbolicIndexingInterface.get_parameter_timeseries_collection(s::NamedSolution) = s.discretes
SymbolicIndexingInterface.symbolic_container(s::NamedSolution) = s.sys
SymbolicIndexingInterface.parameter_values(s::NamedSolution) = SymbolicIndexingInterface.parameter_values(s.discretes)
function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        s::NamedSolution, ps::Vector{Float64}, args::Pair...
    )
    return SymbolicIndexingInterface.with_updated_parameter_timeseries_values(s.sys, ps, args...)
end

@testset "Saved states preserve clock identifiers and initialized samples" for (a, b, wrap) in (
        (:event, :other, identity), (1, 2, identity), (:event, 2, identity),
        (1, :other, identity), (Int32(1), Int32(2), identity), (:event, :other, ClockBuffers), (1, 2, dictionary_clocks),
    )
    event = SymbolicIndexingInterface.ParameterTimeseriesIndex(a, 1)
    clocks = Dict(
        :p => event, :q => SymbolicIndexingInterface.ParameterTimeseriesIndex(b, 1),
        :r => SymbolicIndexingInterface.ParameterTimeseriesIndex(b, 2)
    )
    sys = NamedClockProvider(SymbolCache([:x, :y], [:p, :q, :r], :t; timeseries_parameters = clocks), wrap)
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, [3.0, 4.0], (0.0, 1.0), zeros(3))
    if wrap === identity
        raw = SciMLBase.create_parameter_timeseries_collection(sys, zeros(3), prob.tspan)
        forwarded = ForwardedProblem(prob, raw)
        @test SymbolicIndexingInterface.symbolic_container(forwarded) === prob
        @test collect(eachindex(SciMLBase.interpolation_history(forwarded))) == [a, b]
        interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[3.0, 4.0], [3.0, 5.0]])
        for sol in (NamedODESolution(raw, sys, interp), NamedRODESolution(raw, sys, interp, nothing))
            @test sol(0.0; idxs = :p) == 7.0
            discs = SciMLBase.get_interpolated_discretes(sol, [0.0], Val{0}, :left)
            @test collect(eachindex(discs)) == [a, b]
            @test discs[a].u == [[7.0]]
        end
        rf = RODEFunction((u, p, t, W) -> u; sys)
        rprob = RODEProblem(rf, prob.u0, prob.tspan, zeros(3))
        for selection in (nothing, [:y, :p, :q])
            _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(rprob, selection)
            states = ss === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
            rsol = SciMLBase.build_solution(rprob, nothing, [0.0, 1.0], states; saved_subsystem = ss)
            @test rsol([0.0]; idxs = :p).u == [7.0]
            @test rsol([0.0]; idxs = :q).u == [11.0]
        end
    end
    for saved in (nothing, [2])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, saved)
        states = saved === nothing ? [[3.0, 4.0], [3.0, 5.0]] : [[4.0], [5.0]]
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], states; saved_subsystem = ss)
        history = SymbolicIndexingInterface.get_parameter_timeseries_collection(sol)
        if saved === nothing && wrap === identity
            @test parent(history) isa NamedTuple
            @test eachindex(history) == (:event, :other)
        else
            @test Set(eachindex(history)) == Set((a, b))
        end
        if wrap === identity
            # The provider's unprojected NamedTuple accepts symbols and native Int.
            @test history[(:other, :event)] == (other = history[:other], event = history[:event])
            if saved !== nothing
                @test history[b] === history[:other]
                @test history[a] === history[:event]
            end
        end
        @test sol([0.0]; idxs = :p).u == [7.0]
        @test sol([0.0]; idxs = :q).u == [11.0]
    end
    if wrap === ClockBuffers
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [2])
        wrapper = SciMLBase.SavedSubsystemWithFallback(ss, sys)
        @test SciMLBase.get_saveable_values(wrapper, [4.0, 3.0, 1.0], a) == [4.0]
        sol = SciMLBase.build_solution(prob, nothing, [0.0], [[4.0]]; saved_subsystem = ss)
        @test SymbolicIndexingInterface.timeseries_parameter_index(sol, :p) == event
        @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 0.0) == [7.0, 11.0, 12.0]
        SciMLBase.save_discretes!(sol, 0.5, [8.0], a)
        @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 0.5) == [8.0, 11.0, 12.0]
    end
    for selection in ([:y, :p], [:y, :p, :q], [:y, :p, :q, :r])
        idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        @test idxs == [2]
        @test a in ss.identity_partitions
        sol = SciMLBase.build_solution(
            prob, nothing, [0.0, 1.0], [[4.0], [5.0]]; saved_subsystem = ss
        )
        history = SymbolicIndexingInterface.get_parameter_timeseries_collection(sol)
        @test SymbolicIndexingInterface.timeseries_parameter_index(sol, :p) == event
        @test history[event] == [7.0]
        # Query the vector first, before scalar replay populates the parameter cache.
        @test sol([0.0]; idxs = :p).u == [7.0]
        if wrap === identity
            @test history[1] === history[:event]
            @test history[2] === history[:other]
            @test first(history[1:2]) === history[:event]
            @test history[Int32(2)] === history[:other]
            @test history[SymbolicIndexingInterface.ParameterTimeseriesIndex(1, 1)] == [7.0]
            if :q in selection
                @test collect(eachindex(history)) == [a, b]
            end
        end
        if :q in selection && :r ∉ selection
            @test length(history[b].u) == length(history[b].t) == 1
            @test history[ss.timeseries_params_map[clocks[:q]]] == [11.0]
            for (times, idx) in ((0.0, 1), ([0.0], 1:1), ([0.0], [1]))
                masked = SciMLBase.mask_discretes(history, times, idx)
                @test masked[ss.timeseries_params_map[clocks[:q]]] == [11.0]
            end
        end
        expected = [7.0, :q in selection ? 11.0 : 0.0, :r in selection ? 12.0 : 0.0]
        @test SymbolicIndexingInterface.parameter_values_at_time(sol, sol, 0.0) == expected
    end
end

@testset "Symbolic queries on projected state samples" begin
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SymbolCache([:x, :y], [], :t))
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    for selection in ([1], [2], [2, 1])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        states = [u[selection] for u in ([1.0, 9.0], [3.0, 6.0])]
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], states; saved_subsystem = ss)
        @test sol(0.0; idxs = 1) == states[1][1]
        @test sol(1.0) == states[2]
        for (i, sym, vals) in ((1, :x, [1.0, 3.0]), (2, :y, [9.0, 6.0]))
            expr = :(2 * $sym + t)
            if i in selection
                @test sol[expr, 2] == 2 * vals[2] + 1
                @test sol(1.0; idxs = expr) == 2 * vals[2] + 1
                @test sol([1.0]; idxs = expr).u == [2 * vals[2] + 1]
                @test sol(0.5, Val{1}; idxs = sym) == vals[2] - vals[1]
                if pkgversion(SymbolicIndexingInterface) >= v"0.3.57"
                    @test SymbolicIndexingInterface.getsym(sol, sym; inbounds = false)(sol, 2) == vals[2]
                end
                @test sol[sym, 2] == vals[2]
                @test sol(0.5; idxs = sym) ≈ sum(vals) / 2
                @test sol([0.0, 1.0]; idxs = sym).u == vals
                @test sol(1.0; idxs = [sym]) == vals[2:2]
                @test sol([1.0]; idxs = [sym]).u == [vals[2:2]]
            else
                @test SymbolicIndexingInterface.state_values(sol, 2)[i] == prob.u0[i]
                @test_throws ArgumentError sol[expr, 2]
                @test_throws ArgumentError sol(1.0; idxs = expr)
                @test_throws ArgumentError sol([1.0]; idxs = expr)
                if pkgversion(SymbolicIndexingInterface) >= v"0.3.57"
                    @test_throws ArgumentError SymbolicIndexingInterface.getsym(sol, sym; inbounds = false)(sol, 2)
                end
                @test_throws ArgumentError sol[sym]
                @test_throws ArgumentError sol[sym, 2]
                @test_throws ArgumentError sol[sym, 1:2]
                @test_throws ArgumentError sol[sym, [1, 2]]
                @test_throws ArgumentError sol[[:x, :y], 2]
                @test_throws ArgumentError sol([1.0]; idxs = sym)
                @test_throws ArgumentError sol(1.0; idxs = sym)
            end
        end
    end
end

struct SavedObservations end
SymbolicIndexingInterface.symbolic_container(::SavedObservations) = SymbolCache([:x, :y], [], :t)
SymbolicIndexingInterface.is_observed(::SavedObservations, sym) = sym in (:twice_x, :twice_y)
function Base.getproperty(::SavedObservations, sym::Symbol)
    sym === :twice_x && return :(2 * x)
    sym === :twice_y && return :(2 * y)
    throw(ArgumentError("Unknown observation $sym"))
end
SymbolicIndexingInterface.observed(::SavedObservations, sym::Expr) = SymbolicIndexingInterface.observed(SymbolicIndexingInterface.symbolic_container(SavedObservations()), sym)
SymbolicIndexingInterface.get_all_timeseries_indexes(::SavedObservations, sym::Symbol) = Set([SymbolicIndexingInterface.ContinuousTimeseries()])
@testset "Raw columns and observed states" begin
    for selector in ([1], [2, 1], [2], [1, 2])
        f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations())
        prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
        ss = SciMLBase.SavedSubsystem(prob, prob.p, selector)
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [u[selector] for u in ([1.0, 9.0], [3.0, 6.0])]; saved_subsystem = ss)
        A = sol([0.0, 1.0])
        @test A.u == sol.u
        @test sol([1.0]; idxs = Any[1]).u == [[sol.u[2][1]]]
        @test sol([1.0]; idxs = Any[1, :t]).u == [[sol.u[2][1], 1.0]]
        for (sym, i, val, name) in ((:x, 1, [1.0, 3.0], :twice_x), (:y, 2, [9.0, 6.0], :twice_y))
            if i in selector
                @test A[sym] == val
                @test sol[name, 2] == 2 * val[2]
                @test sol(1.0; idxs = name) == 2 * val[2]
                @test sol([0.0, 1.0]; idxs = name).u == 2 .* val
                @test A[name] == 2 .* val
            else
                @test_throws ArgumentError A[sym]
                @test_throws ArgumentError sol[name, 2]
                @test_throws ArgumentError sol([1.0]; idxs = name)
                @test_throws ArgumentError sol(1.0; idxs = name)
                @test_throws ArgumentError A[name]
            end
        end
    end
    obs(::Expr, u::Vector{Float64}, p, t) = 2 * u[1] + t
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SymbolCache([:x, :y], [], :t), observed = obs)
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    for selector in ([1], [1, 2], [2, 1])
        ss = SciMLBase.SavedSubsystem(prob, prob.p, selector)
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 1.0], [u[selector] for u in ([1.0, 9.0], [3.0, 6.0])]; saved_subsystem = ss)
        expr = :(2 * x + t)
        @test sol[expr, 2] == 7.0
        @test sol([1.0])[expr] == [7.0]
        @test sol(1.0; idxs = expr) == 7.0
        @test sol([1.0]; idxs = expr).u == [7.0]
    end
end

@testset "ReturnCode success classification" begin
    successful = (
        ReturnCode.Success,
        ReturnCode.Terminated,
        ReturnCode.ExactSolutionLeft,
        ReturnCode.ExactSolutionRight,
        ReturnCode.FloatingPointLimit,
        ReturnCode.StalledSuccess,
    )
    unsuccessful = filter(code -> code ∉ successful, instances(ReturnCode.T))

    @test all(SciMLBase.successful_retcode, successful)
    @test all(!SciMLBase.successful_retcode(code) for code in unsuccessful)
    @test ReturnCode.Default in unsuccessful
    @test ReturnCode.Singular in unsuccessful
    @test !SciMLBase.successful_retcode(ReturnCode.Singular)
    @test ReturnCode.Stalled in unsuccessful
    @test SciMLBase.successful_retcode(ConvertibleRetcode(ReturnCode.Success))
    @test !SciMLBase.successful_retcode(ConvertibleRetcode(ReturnCode.MaxIters))
end

@testset "Empty save_idxs for static states" begin
    f = ODEFunction((u, p, t) -> u; sys = SymbolCache([:x, :y], [], :t))
    for initial in (SVector(1.0, 9.0), MVector(1.0, 9.0))
        prob = ODEProblem(f, initial, (0.0, 1.0))
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, Int[])
        sol = SciMLBase.build_solution(prob, nothing, [0.0], [Float64[]]; saved_subsystem = ss)
        restored = SymbolicIndexingInterface.state_values(sol, 1)
        @test restored isa typeof(initial)
        @test restored == initial
        if initial isa MVector
            @test restored !== initial
        end
    end
end

struct DownstreamLikeSolution
    retcode::SciMLBase.ReturnCode.T
    payload::Symbol
end

SciMLBase.solution_new_retcode(sol::DownstreamLikeSolution, retcode) =
    DownstreamLikeSolution(retcode, sol.payload)

@testset "solution_new_retcode extension contract" begin
    binding = Base.Docs.Binding(SciMLBase, :solution_new_retcode)
    @test Base.Docs.meta(SciMLBase)[binding].order == [Union{}]

    doc = (@doc SciMLBase.solution_new_retcode)
    @test occursin("Solver packages extend this generic", sprint(show, doc))

    sol = DownstreamLikeSolution(ReturnCode.Default, :payload)
    updated = SciMLBase.solution_new_retcode(sol, ReturnCode.Success)
    @test updated.retcode === ReturnCode.Success
    @test updated.payload === sol.payload
end

@testset "NonlinearSolution retcode type parameter" begin
    u = [1.0, 2.0]
    resid = [0.0, 0.0]
    nlsol = SciMLBase.NonlinearSolution(
        u, resid, nothing, nothing, ReturnCode.Success,
        nothing, nothing, nothing, nothing, nothing
    )
    @test fieldtype(typeof(nlsol), :retcode) === ReturnCode.T
    @test SciMLBase.successful_retcode(nlsol)

    wrapped_retcode = Ref(ReturnCode.MaxIters)
    wrapped_sol = SciMLBase.solution_new_retcode(nlsol, wrapped_retcode)
    @test wrapped_sol.retcode === wrapped_retcode
    @test fieldtype(typeof(wrapped_sol), :retcode) === typeof(wrapped_retcode)

    carried = SciMLBase.solution_new_retcode(nlsol, ConvertibleRetcode(ReturnCode.Success))
    @test fieldtype(typeof(carried), :retcode) === ConvertibleRetcode
    @test SciMLBase.successful_retcode(carried)

    @test fieldtype(
        typeof(SciMLBase.sensitivity_solution(wrapped_sol, u)), :retcode
    ) === typeof(wrapped_retcode)

    # `NonlinearSolution{...}` spelled with the ten non-`RC` parameters still
    # constructs, inferring `RC` from the `retcode` argument.
    compat_sol = SciMLBase.NonlinearSolution{
        Float64, 1, typeof(u), typeof(resid), Nothing, Nothing,
        Any, Nothing, Nothing, Nothing,
    }(
        u, resid, nothing, nothing, ReturnCode.Success, [0.1, 0.2],
        nothing, nothing, nothing, nothing
    )
    @test fieldtype(typeof(compat_sol), :retcode) === ReturnCode.T
    @test compat_sol.original == [0.1, 0.2]
end

struct MockParameterTimeseriesSolution <:
    SciMLBase.AbstractODESolution{Float64, 2, Vector{Vector{Float64}}}
    discretes::ParameterTimeseriesCollection
end

SymbolicIndexingInterface.is_parameter_timeseries(::Type{MockParameterTimeseriesSolution}) =
    Timeseries()
SymbolicIndexingInterface.get_parameter_timeseries_collection(
    sol::MockParameterTimeseriesSolution
) = sol.discretes

@testset "Discrete parameter storage uses the SII interface" begin
    discrete = DiffEqArray([[1.0]], [0.0])
    sol = MockParameterTimeseriesSolution(ParameterTimeseriesCollection((discrete,), ()))

    named = MockParameterTimeseriesSolution(ParameterTimeseriesCollection((; event = discrete), ()))
    interp = SciMLBase.get_interpolated_discretes(named, [0.0], Val{0}, :left)
    @test interp[:event].u == [[1.0]]

    @test is_parameter_timeseries(sol) == Timeseries()
    @test get_parameter_timeseries_collection(sol) === sol.discretes

    SciMLBase.save_discretes!(sol, 1.0, [2.0], 1)
    @test discrete.t == [0.0, 1.0]
    @test discrete.u == [[1.0], [2.0]]
end

@testset "Holding a discrete without a saved value at the time is an error" begin
    @test SciMLBase.hold_discrete([[1.0], [2.0]], [0.0, 0.5], 0.7).u == [[2.0]]
    caught(f) =
    try
        f()
        nothing
    catch err
        err
    end
    err = caught(() -> SciMLBase.hold_discrete(Vector{Float64}[], Float64[], 0.7))
    @test err isa ErrorException
    @test occursin("none of its values were saved", err.msg)
    err = caught(() -> SciMLBase.hold_discrete([[1.0]], [0.5], 0.2))
    @test err isa ErrorException
    @test occursin("before initial save 0.5", err.msg)
end

struct DiscreteInterpolationSystem{C}
    cache::C
end

SymbolicIndexingInterface.symbolic_container(sys::DiscreteInterpolationSystem) = sys.cache

function SciMLBase.create_parameter_timeseries_collection(::DiscreteInterpolationSystem, p, tspan)
    return ParameterTimeseriesCollection((DiffEqArray([only(p)], [first(tspan)]),), p)
end

function SymbolicIndexingInterface.with_updated_parameter_timeseries_values(
        ::DiscreteInterpolationSystem, ::Tuple{Float64}, update::Pair
    )
    return (last(update),)
end

@testset "Discrete parameter interpolation continuity" begin
    cache = SymbolCache([:x], [:p], :t; timeseries_parameters = Dict(:p => ParameterTimeseriesIndex(1, 1)))
    sys = DiscreteInterpolationSystem(cache)
    for prob in (
            ODEProblem(ODEFunction((u, p, t) -> [1.0]; sys), [0.0], (0.0, 3.0), (0.0,)),
            RODEProblem(RODEFunction((u, p, t, W) -> [1.0]; sys), [0.0], (0.0, 3.0), (0.0,)),
        )
        sol = SciMLBase.build_solution(prob, nothing, [0.0, 3.0], [[0.0], [3.0]])
        for (t, p) in [(0.0, 1.0), (1.0, 2.0), (1.0, 3.0), (1.0, 4.0), (2.0, 5.0)]
            SciMLBase.save_discretes!(sol, t, p, 1)
        end

        @test sol(1.0; idxs = :p) == 1.0
        @test sol(2.0; idxs = :p) == 4.0
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        for (continuity, expected) in (
                (:left, [0.0, 1.0, 1.0, 4.0, 4.0, 5.0]),
                (:right, [1.0, 1.0, 4.0, 4.0, 5.0, 5.0]),
            )
            @test sol(1.0; idxs = [:x, :p], continuity) == [1.0, expected[3]]
            @test sol(2.0; idxs = [:x, :p], continuity) == [2.0, expected[5]]
            @test sol(times; idxs = :p, continuity).u == expected
            @test sol(times; idxs = [:x, :p], continuity).u == [[t, p] for (t, p) in zip(times, expected)]
            sampled = get_parameter_timeseries_collection(sol(times; continuity))
            @test sampled[ParameterTimeseriesIndex(1, 1)] == expected
        end
    end
end

@testset "ODESolution property replacement preserves state metadata" begin
    f = (u, p, t) -> nothing

    null_prob = ODEProblem(f, nothing, (0.0, 1.0))
    null_sol = SciMLBase.build_solution(
        null_prob, :NoAlgorithm, [0.0, 1.0], [nothing, nothing]; interp = nothing
    )
    @test null_sol isa ODESolution{Any, 2}

    for updated in (
            setproperties(null_sol, (retcode = ReturnCode.Success,)),
            SciMLBase.solution_new_retcode(null_sol, ReturnCode.Success),
        )
        @test typeof(updated) === typeof(null_sol)
        @test updated.u === null_sol.u
        @test updated.retcode == ReturnCode.Success
    end

    wrapped_retcode = Ref(ReturnCode.MaxIters)
    wrapped_sol = SciMLBase.solution_new_retcode(null_sol, wrapped_retcode)
    @test wrapped_sol.retcode === wrapped_retcode
    @test fieldtype(typeof(wrapped_sol), :retcode) === typeof(wrapped_retcode)
    @test typeof(setproperties(null_sol, (u = copy(null_sol.u),))) === typeof(null_sol)
    no_saved_states = setproperties(null_sol, (u = nothing,))
    @test no_saved_states isa ODESolution{Any, 2}
    @test no_saved_states.u === nothing

    for u0 in (1.0, [1.0, 2.0])
        prob = ODEProblem(f, u0, (0.0, 1.0))
        sol = SciMLBase.build_solution(
            prob, :NoAlgorithm, [0.0], [deepcopy(u0)]; interp = nothing
        )
        for updated in (
                setproperties(sol, (retcode = ReturnCode.Success,)),
                SciMLBase.solution_new_retcode(sol, ReturnCode.Success),
            )
            @test typeof(updated) === typeof(sol)
            @test updated.u === sol.u
            @test updated.retcode == ReturnCode.Success
        end
        @test typeof(setproperties(sol, (u = copy(sol.u),))) === typeof(sol)
    end
end

@testset "A * sol for AbstractNoTimeSolution" begin
    u = [1.0, -1.0]
    sol = SciMLBase.build_linear_solution(nothing, u, zero(u), nothing)

    # Plain matrix * LinearSolution: forwards to A * sol.u
    A = [1.0 2.0; 3.0 4.0]
    @test A * sol == A * u
    @test norm(A * sol .- A * u) < 1.0e-12

    # Each disambiguator: result must match A * sol.u and not throw ambiguity.
    @test Diagonal([2.0, 3.0]) * sol == Diagonal([2.0, 3.0]) * u
    @test LowerTriangular([1.0 0.0; 2.0 3.0]) * sol ==
        LowerTriangular([1.0 0.0; 2.0 3.0]) * u
    @test UpperTriangular([1.0 2.0; 0.0 3.0]) * sol ==
        UpperTriangular([1.0 2.0; 0.0 3.0]) * u
    v = [0.5, 0.25]
    @test v' * sol == v' * u
    @test transpose(v) * sol == transpose(v) * u

    # StaticMatrix * LinearSolution must not be ambiguous (regression: LinearSolve.jl
    # static_arrays test was triggering MethodError between StaticArrays' and SciMLBase's
    # *(::AbstractMatrix, ::AbstractNoTimeSolution)).
    SA = @SMatrix [1.0 2.0; 3.0 4.0]
    su = @SVector [1.0, -1.0]
    ssol = SciMLBase.build_linear_solution(nothing, su, zero(su), nothing)
    @test SA * ssol == SA * su
end

@testset "plot ODE solution" begin
    f = ODEFunction((u, p, t) -> -u, analytic = (u0, p, t) -> u0 * exp(-t))
    ode = ODEProblem(f, 1.0, (0.0, 1.0))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, [ode.tspan[begin]], [ode.u0])
    for t in Iterators.drop(range(ode.tspan..., length = 5), 1)
        push!(sol.t, t)
        push!(sol.u, ode.u0)
    end

    int_vars = SciMLBase.interpret_vars(nothing, sol) # nothing = idxs
    plot_vecs,
        labels = SciMLBase.diffeq_to_arrays(
        sol,
        true, # plot_analytic
        true, # denseplot
        10, # plotdensity
        ode.tspan,
        int_vars,
        :identity,
        nothing
    ) # tscale
    @test plot_vecs[2][:, 2] ≈ @. exp(-plot_vecs[1][:, 2])
end

# Regression test for #1335 / OrdinaryDiffEq.jl#3573: under
# RecursiveArrayTools v4 / SciMLBase v3, `length(sol::ODESolution)` is
# `prod(size(sol)) = state_dim * n_timesteps`, not the timestep count.
# `diffeq_to_arrays` was using `end_idx = length(sol)` which then
# blew up on `sol.t[end_idx]` for any multi-state solve. The scalar
# "plot ODE solution" testset above doesn't catch this because
# state_dim == 1. This exercises the multi-state path through the
# Makie extension's `convert_arguments` entry (tspan === nothing,
# denseplot = true).
@testset "plot multi-state ODE solution (length(sol) != length(sol.t))" begin
    f = ODEFunction((du, u, p, t) -> (du .= -u))
    ode = ODEProblem(f, [1.0, 2.0, 3.0], (0.0, 1.0))
    sol = SciMLBase.build_solution(
        ode, :NoAlgorithm, [ode.tspan[begin]], [copy(ode.u0)]
    )
    for t in Iterators.drop(range(ode.tspan..., length = 8), 1)
        push!(sol.t, t)
        push!(sol.u, copy(ode.u0))
    end
    @test length(sol) != length(sol.t)  # 24 vs 8 — the precondition

    int_vars = SciMLBase.interpret_vars(nothing, sol)
    plot_vecs, labels = SciMLBase.diffeq_to_arrays(
        sol,
        false,                # plot_analytic
        true,                 # denseplot — exercises the end_idx path
        10 * length(sol.t),   # plotdensity (matches @recipe default shape)
        nothing,              # tspan === nothing — triggers `end_idx = length(sol)`
        int_vars,
        :identity,
        nothing               # plotat
    )
    @test length(plot_vecs) == 2
    @test length(labels) == 3
    @test all(size(v, 1) > 0 for v in plot_vecs)
end

# #360: check plot dims from transform output, not idxs input arity.
@testset "plot idxs with mixed input arity but matching output dims (#360)" begin
    f = ODEFunction((du, u, p, t) -> (du .= -u))
    t = collect(0.0:0.25:1.0)
    u = [[1.0, 2.0, 10.0 + tt, 20.0 + 2tt] for tt in t]
    ode = ODEProblem(f, u[1], (t[1], t[end]))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, t, u)

    adder(tt, a, b) = (tt, a + b)
    adder3(tt, a, b) = (tt, a, b)
    g(tt::Float64, x::Float64) = (tt, x)
    dom(tt, x) = (tt, sqrt(x - 2))

    function plot_sparse(idxs)
        int_vars = SciMLBase.interpret_vars(idxs, sol)
        return SciMLBase.diffeq_to_arrays(
            sol, false, false, 100, nothing, int_vars, :identity, nothing
        )
    end

    u3 = [uu[3] for uu in u]
    u3pu4 = [uu[3] + uu[4] for uu in u]

    for idxs in ([3, (adder, 0, 3, 4)], [(0, 3), (adder, 0, 3, 4)])
        plot_vecs, labels = plot_sparse(idxs)
        @test length(plot_vecs) == 2
        @test size(plot_vecs[1], 2) == 2
        @test plot_vecs[1][:, 1] ≈ t
        @test plot_vecs[2][:, 1] ≈ u3
        @test plot_vecs[1][:, 2] ≈ t
        @test plot_vecs[2][:, 2] ≈ u3pu4
        @test labels == ["u[3]", "f(t,u[3],u[4])"]
    end

    _, labels01 = plot_sparse((0, 1))
    @test labels01 == ["u[1]"]

    plot_vecs_g, labels_g = plot_sparse([(g, 0, 3)])
    @test plot_vecs_g[1][:, 1] ≈ t
    @test plot_vecs_g[2][:, 1] ≈ u3
    @test labels_g == ["f(t,u[3])"]

    plot_vecs_dom, labels_dom = plot_sparse([(dom, 0, 3)])
    @test plot_vecs_dom[1][:, 1] ≈ t
    @test plot_vecs_dom[2][:, 1] ≈ sqrt.(u3 .- 2)
    @test labels_dom == ["f(t,u[3])"]

    err = try
        plot_sparse([3, (adder3, 0, 3, 4)])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("output dimension", sprint(showerror, err))
end

@testset "interpolate empty ODE solution" begin
    f = (u, p, t) -> -u
    ode = ODEProblem(f, 1.0, (0.0, 1.0))
    sol = SciMLBase.build_solution(ode, :NoAlgorithm, [ode.tspan[begin]], [ode.u0])
    @test sol(0.0) == 1.0
    @test sol([0.0, 0.0]) == [1.0, 1.0]
    # test that indexing out of bounds doesn't segfault
    @test_throws ErrorException sol(1)
    @test_throws ErrorException sol(-0.5)
    @test_throws ErrorException sol([0, -0.5, 0])
end

@testset "interpolate with empty idxs" begin
    f = (u, p, t) -> u
    sol1 = SciMLBase.build_solution(
        ODEProblem(f, 1.0, (0.0, 1.0)), :NoAlgorithm, 0.0:0.1:1.0, exp.(0.0:0.1:1.0)
    )
    sol2 = SciMLBase.build_solution(
        ODEProblem(f, [1.0, 2.0], (0.0, 1.0)), :NoAlgorithm,
        0.0:0.1:1.0, vcat.(exp.(0.0:0.1:1.0), 2exp.(0.0:0.1:1.0))
    )
    for sol in [sol1, sol2]
        @test sol(0.15; idxs = []) == Float64[]
        @test sol(0.15; idxs = Int[]) == Float64[]
        @test sol([0.15, 0.25]; idxs = []) == [Float64[], Float64[]]
        @test sol([0.15, 0.25]; idxs = Int[]) == [Float64[], Float64[]]
    end
end

@testset "iterate uses AbstractArray fallback, not container-yielding" begin
    using LinearAlgebra
    f = (u, p, t) -> -u
    ode = ODEProblem(f, [1.0, 2.0], (0.0, 1.0))
    sol = SciMLBase.build_solution(
        ode, :NoAlgorithm, collect(0.0:0.1:1.0),
        [[exp(-t), 2exp(-t)] for t in 0.0:0.1:1.0]
    )
    first_elem, _ = iterate(sol)
    @test !(first_elem isa typeof(sol))
    # `LinearAlgebra.norm(sol)` must not throw `norm_recursive_check`.
    @test isfinite(LinearAlgebra.norm(sol))
    @test sol ≈ sol
end

@testset "solution_new_original_retcode type inference" begin
    # Regression test: `solution_new_original_retcode` must not widen the
    # returned ODESolution's type parameters through the Accessors / setproperties
    # rebuild chain even when callers annotate the `original` argument as the
    # bare `NonlinearSolution` UnionAll (see BoundaryValueDiffEqCore.__build_solution).
    # See https://github.com/SciML/BoundaryValueDiffEq.jl/issues/479.
    f = (u, p, t) -> -u
    ode = ODEProblem(f, [1.0, 2.0], (0.0, 1.0))
    odesol = SciMLBase.build_solution(
        ode, :NoAlgorithm, collect(0.0:0.1:1.0),
        [[exp(-t), 2exp(-t)] for t in 0.0:0.1:1.0],
    )

    # Build a NonlinearSolution whose 7th (O = original) type parameter is
    # pinned to `Any` --- matches NonlinearSolveBase.build_solution_less_specialize.
    u = [1.0, 2.0]
    resid = [0.0, 0.0]
    nlsol = SciMLBase.NonlinearSolution{
        Float64, 1, typeof(u), typeof(resid), Nothing, Nothing,
        Any, Nothing, Nothing, Nothing,
    }(
        u, resid, nothing, nothing, SciMLBase.ReturnCode.Success, [0.1, 0.2],
        nothing, nothing, nothing, nothing
    )

    # Direct concrete call: must be fully inferable.
    @inferred SciMLBase.solution_new_original_retcode(
        odesol, nlsol, SciMLBase.ReturnCode.Success, resid,
    )

    # Caller with bare `::NonlinearSolution` annotation (mimicking BVDE's
    # __build_solution): the inferred return type must NOT collapse to the
    # bare `ODESolution` UnionAll.
    bvde_like(o, n::SciMLBase.NonlinearSolution) = SciMLBase.solution_new_original_retcode(
        o, n, SciMLBase.ReturnCode.Success, n.resid,
    )
    rt_bare = Base.return_types(bvde_like, (typeof(odesol), SciMLBase.NonlinearSolution))[1]
    @test rt_bare !== SciMLBase.ODESolution

    # And when the concrete nlsol type is known at the call site, inference
    # must produce a fully concrete ODESolution type.
    @inferred bvde_like(odesol, nlsol)
end

@testset "save_idxs rejects observed quantities" begin
    # SymbolCache treats Expr as observed (SII). Full MTK observed coverage is
    # in test/downstream/solution_interface.jl.
    sc = SymbolCache([:x, :y], [:p], :t)
    p = [0.5]
    obs = :(x + y)
    @test is_observed(sc, obs)
    @test !is_variable(sc, obs)

    err = try
        SciMLBase.SavedSubsystem(sc, p, [obs])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("observed", msg)
    @test occursin("1036", msg)
    @test occursin("SavingCallback", msg)

    # Direct helper used by both SavedSubsystem and translate_symbolic_save_idxs.
    err_helper = SciMLBase._invalid_save_idxs_symbol_error(sc, obs)
    @test err_helper isa ArgumentError
    @test occursin("observed", sprint(showerror, err_helper))

    # Non-observed garbage still uses the generic rejection path.
    err3 = try
        SciMLBase.SavedSubsystem(sc, p, [:not_a_state])
        nothing
    catch e
        e
    end
    @test err3 isa ArgumentError
    @test occursin(
        "Can only save variables and timeseries parameters", sprint(showerror, err3)
    )
    @test !occursin("observed variables via `save_idxs`", sprint(showerror, err3))

    # State selection still works.
    ss = SciMLBase.SavedSubsystem(sc, p, [:x])
    @test ss isa SciMLBase.SavedSubsystem
    @test SciMLBase.get_saved_state_idxs(ss) == [1]
end

@testset "integer save_idxs state mapping" begin
    syms = [:x, :y, :z]
    sc = SymbolCache(syms, [], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> -u; sys = sc), [1.0, 2.0, 3.0], (0.0, 1.0))
    ts = [0.0, 1.0]
    for idx in eachindex(syms)
        expected = [prob.u0[idx], prob.u0[idx] / 2]
        for selection in (idx, [idx], syms[idx])
            save_idxs, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
            @test save_idxs == (selection isa Vector ? [idx] : idx)
            @test ss.state_map == Dict(idx => 1)
            @test SciMLBase.get_saved_state_idxs(ss) == [idx]
            us = save_idxs isa Int ? expected : [[v] for v in expected]
            sol = SciMLBase.build_solution(prob, nothing, ts, us; saved_subsystem = ss)
            @test sol[syms[idx]] == expected
        end
    end
end

@testset "SavedStateView exposes originating solution via symbolic_container" begin
    seen_sols = Any[]
    function obs(::Expr, u, p, t)
        push!(seen_sols, SymbolicIndexingInterface.symbolic_container(u))
        return 2 * u[1] + t
    end
    f = ODEFunction((u, p, t) -> [2.0, -3.0]; sys = SavedObservations(), observed = obs)
    prob = ODEProblem(f, [1.0, 9.0], (0.0, 1.0))
    _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:x])
    sol1 = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[1.0], [3.0]];
        saved_subsystem = ss, interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[1.0], [3.0]]),
    )
    sol2 = SciMLBase.build_solution(
        prob, nothing, [0.0, 1.0], [[2.0], [5.0]];
        saved_subsystem = ss, interp = SciMLBase.LinearInterpolation([0.0, 1.0], [[2.0], [5.0]]),
    )
    @test sol1[:twice_x] == [2.0, 7.0]
    @test sol1[:twice_x, 2] == 7.0
    @test sol1(0.5; idxs = :twice_x) == 4.5
    @test sol1([0.0, 1.0]; idxs = :twice_x).u == [2.0, 7.0]
    @test length(seen_sols) == 6
    @test all(s -> s === sol1, seen_sols)

    empty!(seen_sols)
    @test sol2[:twice_x] == [4.0, 11.0]
    @test sol2(0.5; idxs = :twice_x) == 7.5
    @test length(seen_sols) == 3
    @test all(s -> s === sol2, seen_sols)
end
