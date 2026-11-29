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
    @test DataFrame(ensemble; idxs = [2, 1])[!, "sol 1: y"] == [20.0, 22.0]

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
