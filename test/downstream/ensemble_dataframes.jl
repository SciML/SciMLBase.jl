using DataFrames, SciMLBase, Test
using SymbolicIndexingInterface: SymbolCache

function saved_solution(times, first_state, second_state; sys = nothing)
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, first_state, (first(times), last(times)))
    return SciMLBase.build_solution(prob, :NoAlgorithm, times, [first_state, second_state])
end

@testset "DataFrame export from saved ensemble trajectories" begin
    times = [0.0, 1.0]
    sys = SymbolCache([:x, :y], Symbol[], :t)
    sol = saved_solution(times, [10.0, 20.0], [11.0, 22.0]; sys)
    other = saved_solution(times, [30.0, 40.0], [31.0, 42.0]; sys)
    ensemble = EnsembleSolution([sol, other], 0.0, true)

    by_index = DataFrame(ensemble; idxs = [1])
    @test by_index.timestamp == times
    @test by_index[!, "sol 1: x"] == [10.0, 11.0]
    @test by_index[!, "sol 2: x"] == [30.0, 31.0]
    @test DataFrame(ensemble; idxs = [:x]) == by_index
    reversed = DataFrame(ensemble; idxs = [2, 1])
    @test names(reversed) == ["timestamp", "sol 1: y", "sol 1: x", "sol 2: y", "sol 2: x"]
    @test reversed[!, "sol 1: y"] == [20.0, 22.0]

    timestamp_sys = SymbolCache([:timestamp, :y], Symbol[], :t)
    timestamp_sol = saved_solution(times, [10.0, 20.0], [11.0, 22.0]; sys = timestamp_sys)
    timestamp_ensemble = EnsembleSolution([timestamp_sol], 0.0, true)
    timestamp_frame = DataFrame(timestamp_ensemble; idxs = [1])
    @test timestamp_frame.timestamp == times
    @test timestamp_frame[!, "sol 1: timestamp"] == [10.0, 11.0]
    @test DataFrame(timestamp_ensemble; idxs = [:timestamp]) == timestamp_frame

    named = DataFrame(sol, [:first_sample, :second_sample])
    @test named.first_sample == [10.0, 20.0]
    @test named.second_sample == [11.0, 22.0]
    @test DataFrame(sol).timestamp == times

    integer_times = saved_solution([0, 1], [10.25, 20.0], [11.5, 22.0])
    integer_frame = DataFrame(EnsembleSolution([integer_times], 0.0, true); idxs = [1])
    @test integer_frame.timestamp == [0, 1]
    @test eltype(integer_frame.timestamp) === Int
    @test integer_frame[!, "sol 1: value1"] == [10.25, 11.5]

    vector_values = saved_solution(times, [[1.0, 2.0], [7.0]], [[3.0, 6.0], [8.0]])
    vector_frame = DataFrame(EnsembleSolution([vector_values], 0.0, true); idxs = [1])
    @test vector_frame[!, "sol 1: value1"] == [[1.0, 2.0], [3.0, 6.0]]

    shifted = saved_solution([0.0, 2.0], [10.0, 20.0], [11.0, 22.0])
    @test_throws ArgumentError DataFrame(EnsembleSolution([sol, shifted], 0.0, true); idxs = [1])
    empty_ensemble = EnsembleSolution(typeof(sol)[], (2, 2, 0), 0.0, true, nothing)
    @test_throws ArgumentError DataFrame(empty_ensemble; idxs = [1])
end

@testset "Export of partial and empty saved states" begin
    times = [0.0, 1.0]
    sys = SymbolCache([:x, :y, :z], Symbol[], :t)
    prob = ODEProblem(ODEFunction((u, p, t) -> u; sys), [10.0, 20.0, 30.0], (0.0, 1.0))
    _, saved_subsystem = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [:z, :y])
    partial = SciMLBase.build_solution(
        prob, :NoAlgorithm, times, [[30.0, 20.0], [33.0, 22.0]]; saved_subsystem
    )
    ensemble = EnsembleSolution([partial], 0.0, true)
    partial_frame = DataFrame(ensemble; idxs = [1, 2])
    @test names(partial_frame) == ["timestamp", "sol 1: z", "sol 1: y"]
    @test partial_frame[!, "sol 1: z"] == [30.0, 33.0]
    @test partial_frame[!, "sol 1: y"] == [20.0, 22.0]
    @test DataFrame(ensemble; idxs = [:z, :y]) == partial_frame
    @test_throws ArgumentError DataFrame(ensemble; idxs = [:x])

    _, saved_subsystem = SciMLBase.get_save_idxs_and_saved_subsystem(prob, 2)
    scalar = SciMLBase.build_solution(prob, :NoAlgorithm, times, [20.0, 22.0]; saved_subsystem)
    scalar_ensemble = EnsembleSolution([scalar], 0.0, true)
    @test DataFrame(scalar_ensemble; idxs = [1])[!, "sol 1: y"] == [20.0, 22.0]
    @test DataFrame(scalar_ensemble; idxs = [:y])[!, "sol 1: y"] == [20.0, 22.0]

    empty_sol = SciMLBase.build_solution(prob, :NoAlgorithm, Int[], Vector{Float64}[])
    empty_frame = DataFrame(EnsembleSolution([empty_sol], 0.0, true); idxs = [:y])
    @test empty_frame.timestamp isa Vector{Int}
    @test empty_frame[!, "sol 1: y"] isa Vector{Float64}
    @test size(empty_frame) == (0, 2)

    unnamed_prob = ODEProblem((u, p, t) -> u, [1.0, 2.0], (0, 1))
    unnamed_empty = SciMLBase.build_solution(
        unnamed_prob, :NoAlgorithm, Int[], Vector{Float64}[]
    )
    unnamed_frame = DataFrame(EnsembleSolution([unnamed_empty], 0.0, true); idxs = [2])
    @test names(unnamed_frame) == ["timestamp", "sol 1: value2"]
    @test unnamed_frame[!, 2] isa Vector{Float64}
    @test size(unnamed_frame) == (0, 2)
end

@testset "Export from a wide saved state" begin
    width = 65_535
    first_state = zeros(width)
    second_state = zeros(width)
    first_state[end] = 10.0
    second_state[end] = 11.0
    sol = saved_solution([0.0, 1.0], first_state, second_state)
    frame = DataFrame(EnsembleSolution([sol], 0.0, true); idxs = [width])
    @test names(frame) == ["timestamp", "sol 1: value65535"]
    @test frame[!, 2] == [10.0, 11.0]
end

@testset "Export of an array-valued subset and unnamed subset" begin
    times = [0.0, 1.0]
    sys = SymbolCache([:x, :y], Symbol[], :t)
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, [[10.0, 15.0], [20.0, 25.0]], (0.0, 1.0))
    y_values = [[20.0, 25.0], [22.0, 27.0]]
    for (selector, samples) in ((2, y_values), (:y, y_values), ([:y], [[u] for u in y_values]))
        _, saved_subsystem = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selector)
        sol = SciMLBase.build_solution(prob, :NoAlgorithm, times, samples; saved_subsystem)
        ensemble = EnsembleSolution([sol], 0.0, true)
        @test DataFrame(ensemble; idxs = [:y])[!, "sol 1: y"] == y_values
        @test DataFrame(ensemble; idxs = [1])[!, "sol 1: y"] == y_values
    end

    sys = SymbolCache(Symbol[], [:p], :t)
    f = ODEFunction((u, p, t) -> u; sys)
    prob = ODEProblem(f, [10.0, 20.0], (0.0, 1.0), [1.0])
    _, saved_subsystem = SciMLBase.get_save_idxs_and_saved_subsystem(prob, [2])
    sol = SciMLBase.build_solution(
        prob, :NoAlgorithm, times, [[20.0], [22.0]]; saved_subsystem
    )
    frame = DataFrame(EnsembleSolution([sol], 0.0, true); idxs = [1])
    @test names(frame) == ["timestamp", "sol 1: value1"]
    @test frame[!, 2] == [20.0, 22.0]
end
