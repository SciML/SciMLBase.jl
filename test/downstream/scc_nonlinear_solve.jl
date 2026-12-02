using SciMLBase, Test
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
