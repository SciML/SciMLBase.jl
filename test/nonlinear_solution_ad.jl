using SciMLBase
using ChainRulesCore: NoTangent, Tangent, Thunk, ZeroTangent, rrule
using SymbolicIndexingInterface: SymbolCache
using Test
using Zygote: Params, gradient, pullback

mutable struct NonlinearSolutionTestPayload
    x::Float64
    y::Float64
end

function nonlinear_residual_loss(sol, r)
    total = zero(eltype(r))
    for i in eachindex(r)
        total += abs2(sol.resid[i])
    end
    return total
end

function nonlinear_residual_control(sol, r)
    rs = sol.resid
    total = zero(eltype(r))
    for i in eachindex(r)
        total += abs2(rs[i])
    end
    return total
end

@testset "NonlinearSolution constructor pullback" begin
    f = NonlinearFunction{false}(
        (u, p) -> u .- p; sys = SymbolCache([:x, :y], [:a, :b])
    )
    u = [1.5, 2.0]
    prob = NonlinearProblem(f, u, [1.0, 3.0])
    resid = f(u, prob.p)
    solution(u, resid, prob) = SciMLBase.build_solution(prob, nothing, u, resid)

    @testset "Residual loss" begin
        loss(r) = 2 * solution(u, r, prob).resid[1] - 3 * solution(u, r, prob).resid[2]
        h = 1.0e-5
        reference = [
            (loss(resid + step) - loss(resid - step)) / (2 * h)
                for step in ([h, 0.0], [0.0, h])
        ]
        dr, = gradient(loss, resid)
        @test dr == [2.0, -3.0]
        @test dr ≈ reference
        @test gradient(() -> loss(resid), Params([resid]))[resid] == [2.0, -3.0]
    end

    @testset "State indexing and reduction" begin
        @test (
            gradient(u, prob) do u, prob
                solution(u, resid, prob)[:x]
            end
        ) == ([1.0, 0.0], nothing)
        @test only(gradient(u -> 3 * sum(solution(u, resid, prob)), u)) == [3.0, 3.0]

        scalar_f = NonlinearFunction{false}((u, p) -> u - p; sys = SymbolCache([:x], [:a]))
        scalar_prob = NonlinearProblem(scalar_f, 2.0, 1.0)
        @test (
            gradient(2.0, scalar_prob) do u, prob
                solution(u, 0.5, prob)[1]
            end
        ) == (1.0, nothing)
        @test (
            gradient(2.0, 0.5) do u, resid
                sol = solution(u, resid, scalar_prob)
                sol[1] + sol.resid
            end
        ) == (1.0, 1.0)
        @test (
            gradient(0.0, 3.0) do left, right
                sol = SciMLBase.build_solution(
                    scalar_prob, nothing, 2.0, 0.5; left, right
                )
                sol.right - sol.left
            end
        ) == (-1.0, 1.0)
    end

    @testset "Combined indexing and residual" begin
        # `sol[:x]` depends only on `u[1]`; `-3 * sol.resid[2]` depends only on
        # `resid[2]`. The mixed loss therefore has gradient `([1, 0], [0, -3])`.
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sol[:x] - 3 * sol.resid[2]
            end
        ) == ([1.0, 0.0], [0.0, -3.0])

        _, back = pullback(u) do state
            sol = solution(state, state, prob)
            sol[1] + 2 * sol.resid[1]
        end
        @test only(back(1.0)) == [3.0, 0.0]
        @test only(back(3.0)) == [9.0, 0.0]
        @test u == [1.5, 2.0]
    end

    @testset "Combined indexing and whole-solution reductions" begin
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sol[:x] + sum(sol)
            end
        ) == ([2.0, 1.0], nothing)
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sum(abs2, sol) + sol[2]
            end
        ) == ([3.0, 5.0], nothing)
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sol[1] + sum(sol[:])
            end
        ) == ([2.0, 1.0], nothing)
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sol[:x] + sol.resid[2] + sum(sol)
            end
        ) == ([2.0, 1.0], [0.0, 1.0])
        @test (
            gradient(u, resid) do u, resid
                sol = solution(u, resid, prob)
                sum(sol) + sol.resid[2] + sol[:x]
            end
        ) == ([2.0, 1.0], [0.0, 1.0])

        built = solution(u, resid, prob)
        @test gradient(sum, built) == ([1.0, 1.0],)
        @test gradient(sol -> sol[:x] + sum(sol), built) == ([2.0, 1.0],)
    end

    @testset "Repeated reads of a nested solution field" begin
        @test only(
            gradient(prob.p) do p
                sol = solution(u, resid, NonlinearProblem(f, u, p))
                sol.prob.p[1] + sol.prob.p[2]
            end
        ) == [1.0, 1.0]
        @test only(
            gradient(prob.p) do p
                sol = solution(u, resid, NonlinearProblem(f, u, p))
                Core.getfield(Core.getfield(sol, :prob), :p)[1] +
                    Core.getfield(Core.getfield(sol, :prob), :p)[2]
            end
        ) == [1.0, 1.0]
        @test (
            gradient(u, prob.p) do state, p
                sol = solution(state, resid, NonlinearProblem(f, u, p))
                sol[1] + getfield(getfield(sol, :prob), :p)[1] +
                    Core.getfield(Core.getfield(sol, :prob), :p)[2]
            end
        ) == ([1.0, 0.0], [1.0, 1.0])
    end

    @testset "Repeated reads of structured solution fields" begin
        @test (
            gradient(2.0, 3.0) do x, y
                sol = SciMLBase.NonlinearSolution(
                    u, resid, prob, nothing, ReturnCode.Default,
                    NonlinearSolutionTestPayload(x, y), nothing, nothing, nothing, nothing
                )
                sol.original.x + sol.original.y
            end
        ) == (1.0, 1.0)
        @test (
            gradient(2.0, 3.0) do x, y
                sol = SciMLBase.build_solution(
                    prob, nothing, u, resid; original = [(; x, y)]
                )
                sol.original[1].x + sol.original[1].y
            end
        ) == (1.0, 1.0)
    end

    @testset "Repeated residual indexing allocations" begin
        small, large = ones(2048), ones(8192)
        growth = map((nonlinear_residual_loss, nonlinear_residual_control)) do loss
            objective(r) = loss(solution(u, r, prob), r)
            @test only(gradient(objective, small)) == 2 * small
            @test only(gradient(objective, large)) == 2 * large
            small_bytes = @allocated gradient(objective, small)
            large_bytes = @allocated gradient(objective, large)
            return large_bytes / small_bytes
        end
        @test growth[1] <= 2 * growth[2]
    end

    @testset "Endpoint field conversion" begin
        left, right = 0.0im, 3.0
        sol = SciMLBase.build_solution(prob, nothing, u, resid; left, right)
        @test sol.right === 3.0 + 0.0im
        S = typeof(sol)
        constructor_args(l, r) = (
            u, resid, prob, sol.alg, sol.retcode, sol.original, l, r, sol.stats, sol.trace,
        )
        @test rrule(S, constructor_args(left, right)...) === nothing
        @test rrule(S, constructor_args(0.0, sol.right)...) === nothing
        right_loss(r) = imag(SciMLBase.build_solution(prob, nothing, u, resid; left, right = r).right)
        left_loss(l) = imag(S(constructor_args(l, sol.right)...).left)
        @test gradient(right_loss, right) == (0.0,)
        @test gradient(left_loss, 0.0) == (0.0,)
    end

    @testset "Direct rule" begin
        sol = solution(u, resid, prob)
        rebuilt, back = rrule(
            typeof(sol), u, resid, prob, sol.alg, sol.retcode, sol.original,
            sol.left, sol.right, sol.stats, sol.trace
        )
        @test typeof(rebuilt) === typeof(sol)

        du = [4.0, 5.0]
        dr = [2.0, -3.0]
        dp = Tangent{typeof(prob)}(; p = [6.0, 7.0])
        cotangent = Tangent{typeof(sol)}(; u = du, resid = dr, prob = dp)
        metadata = (ZeroTangent(), NoTangent(), ntuple(_ -> ZeroTangent(), 5)...)
        @test back(cotangent) == (NoTangent(), du, dr, dp, metadata...)
        @test back(Thunk(() -> cotangent)) == back(cotangent)
        @test back(ZeroTangent()) == (
            NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent(), metadata...,
        )
        @test all(entry -> entry isa NoTangent, back(NoTangent()))
        @test back(sol) == (NoTangent(), u, ntuple(_ -> NoTangent(), 9)...)

        state_tangent = Tangent{typeof(sol)}(; u = du)
        for perturbed in (sol + state_tangent, state_tangent + sol)
            @test perturbed isa typeof(sol) && perturbed.u == u + du
        end
    end
end
