using SciMLBase
using Test
using TimerOutputs: TimerOutput, @timeit

struct UntimedSolverResult <: SciMLBase.AbstractNonlinearSolution{Float64, 1}
    u::Vector{Float64}
    resid::Vector{Float64}
    prob::Nothing
    alg::Nothing
    retcode::ReturnCode.T
    original::Nothing
    left::Nothing
    right::Nothing
    stats::Nothing
end

@testset "NonlinearSolution timing and constructors" begin
    u = [2.0]
    resid = [0.0]
    prob = NonlinearProblem((u, p) -> u .- p, [1.0], 2.0)
    retcode = ReturnCode.Success
    original = Ref(:solver_result)
    args = (u, resid, prob, nothing, retcode, original, nothing, nothing, nothing, nothing)
    timer = TimerOutput()
    @timeit timer "residual" prob.f(u, prob.p)

    @testset "Explicit constructors" begin
        legacy_type = SciMLBase.NonlinearSolution{
            Float64, 1, typeof(u), typeof(resid), typeof(prob), Nothing,
            Any, Nothing, Nothing, Nothing,
        }
        @testset "Inferred return-code type" begin
            legacy = legacy_type(args...)
            @test fieldtype(typeof(legacy), :original) === Any
            @test fieldtype(typeof(legacy), :retcode) === typeof(retcode)
            @test legacy.original === original
            @test legacy.timer_outputs === nothing
        end
        @testset "Explicit return-code type" begin
            explicit = legacy_type{Any}(args...)
            @test fieldtype(typeof(explicit), :original) === Any
            @test fieldtype(typeof(explicit), :retcode) === Any
            @test explicit.retcode === retcode
            @test explicit.timer_outputs === nothing

            rebuilt = typeof(explicit)(args...)
            @test typeof(rebuilt) === typeof(explicit)
            @test rebuilt.original === original
            @test rebuilt.timer_outputs === nothing
        end
    end

    @testset "Solution builder" begin
        timed = SciMLBase.build_solution(prob, nothing, u, resid; timer_outputs = timer)
        @test timed.timer_outputs === timer
        @test SciMLBase.build_solution(prob, nothing, u, resid).timer_outputs === nothing
    end

    @testset "Sensitivity reconstruction" begin
        timed = SciMLBase.NonlinearSolution(args..., timer)
        new_u = copy(u)
        reconstructed = SciMLBase.sensitivity_solution(timed, new_u)
        @test reconstructed.u === new_u
        @test reconstructed.timer_outputs === timer
        @test SciMLBase.sensitivity_solution(SciMLBase.NonlinearSolution(args...), new_u).timer_outputs === nothing

        legacy = UntimedSolverResult(u, resid, nothing, nothing, retcode, nothing, nothing, nothing, nothing)
        @test SciMLBase.sensitivity_solution(legacy, new_u).timer_outputs === nothing
    end
end
