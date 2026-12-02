using OrdinaryDiffEq, Test
using SciMLBase: successful_retcode

# https://github.com/SciML/OrdinaryDiffEq.jl/issues/2719

# set up functions
function f1!(du, u, p, t)
    du .= -u .^ 2
    return nothing
end

function f2!(du, u, p, t)
    du .= 2u
    return nothing
end

function f!(du, u, p, t)
    du .= -u .^ 2 .+ 2u
    return nothing
end

#create problems
u0 = ones(2)
tspan = (0.0, 1.0)
prob = ODEProblem(f!, u0, tspan)
f_split! = SplitFunction(f1!, f2!)
prob_split = SplitODEProblem(f_split!, u0, tspan)

#solve
sol = solve(prob, Rodas5P())
sol_split = solve(prob_split, Rodas5P())

#tests
@test sol_split == sol

@testset "Solve-time initial state for a split ODE" begin
    f1! = (du, u, p, t) -> (du .= 2 .* u)
    f2! = (du, u, p, t) -> (du .= u)
    tspan = (0.0, 0.5)
    for prob in (
            ODEProblem(SplitFunction{true}(f1!, f2!), nothing, tspan),
            SplitODEProblem(f1!, f2!, nothing, tspan),
        )
        @testset "$(typeof(prob.problem_type))" begin
            sol = solve(prob, Tsit5(); u0 = [1.0, 2.0], abstol = 1.0e-10, reltol = 1.0e-10)
            @test successful_retcode(sol)
            @test sol.t[end] == last(tspan)
            @test sol.u[end] ≈ exp(1.5) .* [1.0, 2.0]
        end
    end
end
