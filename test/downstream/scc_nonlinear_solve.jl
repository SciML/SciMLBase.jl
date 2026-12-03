using SciMLBase, SymbolicIndexingInterface, Test
import NonlinearSolve, SCCNonlinearSolve

@testset "SCCNonlinearProblem with a guess-less first linear block" begin
    function update_second_block!(p, sols)
        p[1] = 3 * sols[1].u[1]
        return nothing
    end

    for wrap in (identity, collect)
        lin = LinearProblem([2.0;;], [4.0])
        nl = NonlinearProblem((u, p) -> u .- p, [0.0], [0.0])
        probs = wrap((lin, nl))
        funs = wrap((Returns(nothing), update_second_block!))
        prob = SCCNonlinearProblem(probs, funs)

        sol = solve(prob)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [2.0, 6.0]
        @test sol.resid ≈ zeros(2) atol = 1.0e-12
    end
end

@testset "SCC steady-state solve after named parameter updates" begin
    blocks = map((:x, :y), (:a, :b), (2.0, 3.0)) do x, k, value
        f = NonlinearFunction{false}((u, p) -> u .- p; sys = SymbolCache([x], [k]))
        NonlinearProblem(f, [0.0], [value])
    end
    prob = SCCSteadyStateProblem(
        blocks, (Returns(nothing), Returns(nothing)), [2.0, 3.0];
        sys = SymbolCache([:x, :y], [:a, :b])
    )
    prob.ps[:a] = 8.0
    prob.ps[:b] = 9.0
    sol = solve(SCCNonlinearProblem(prob))
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [8.0, 9.0]
end

@testset "SCC steady-state solve with tied parameter names" begin
    blocks = map((:x, :y), (:a, :shared)) do x, k
        f = NonlinearFunction{false}((u, p) -> u .- p; sys = SymbolCache([x], [k]))
        NonlinearProblem(f, [0.0], [2.0])
    end
    prob = SCCSteadyStateProblem(
        blocks, (Returns(nothing), Returns(nothing)), [2.0];
        sys = SymbolCache([:x, :y], Dict(:a => 1, :shared => 1))
    )
    for (name, value) in ((:shared, 8.0), (:a, 5.0))
        prob.ps[name] = value
        @test (prob.ps[:a], prob.ps[:shared]) == (value, value)
        @test (blocks[1].p[1], blocks[2].p[1]) == (value, value)
        sol = solve(SCCNonlinearProblem(prob))
        @test SciMLBase.successful_retcode(sol)
        @test sol.u ≈ [value, value]
    end
end

@testset "SCC steady-state root from replacement guess" begin
    block = NonlinearProblem((u, p) -> u .^ 2 .- p, [1.0], [1.0])
    prob = SCCSteadyStateProblem((block,), (Returns(nothing),), block.p, true)
    replacements = (remake(block; u0 = [-1.0]),)
    remade = remake(prob; probs = replacements, p = [4.0])
    sol = solve(SCCNonlinearProblem(remade))
    @test SciMLBase.successful_retcode(sol)
    @test sol.u ≈ [-2.0]
end
