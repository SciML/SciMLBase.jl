using Test, SciMLBase

struct FallbackProblem <: SciMLBase.AbstractSciMLProblem
    value::Int
end

struct DelegatingLinearProblem <: SciMLBase.AbstractLinearProblem{Int, false}
    b::Int
end

function Base.show(io::IO, ::MIME"text/plain", prob::DelegatingLinearProblem)
    print(io, "Custom linear problem: ")
    return show(io, prob)
end

function showtest(x, with_color = true)
    return sprint() do io
        Base.show(IOContext(io, :color => with_color), MIME"text/plain"(), x)
    end
end

@testset "Respect :color setting in IOContext" begin
    local prob = ODEProblem((u, p, t) -> u, 1.0, (0.0, 1.0), ones(1, 1))

    # This test might be too specific
    # @test showtest(prob, true) == "\e[36mODEProblem\e[0m with uType \e[36mFloat64\e[0m and tType \e[36mFloat64\e[0m. In-place: \e[36mfalse\e[0m\ntimespan: (0.0, 1.0)\nu0: 1.0"

    # Only test whether the colorizers are printed:
    @test occursin(SciMLBase.TYPE_COLOR, showtest(prob, true))
    @test occursin(SciMLBase.NO_COLOR, showtest(prob, true))

    @test !occursin(SciMLBase.TYPE_COLOR, showtest(prob, false))
    @test !occursin(SciMLBase.NO_COLOR, showtest(prob, false))
end

@testset "Problem display" begin
    ode = ODEProblem((u, p, t) -> u, 1.0, (0.0, 1.0))
    linear = LinearProblem(ones(1, 1), [1.0])
    custom = FallbackProblem(42)

    @test occursin("timespan: (0.0, 1.0)", repr(ode))
    @test occursin("b: ", sprint(print, linear))
    @test occursin("(42)", repr(custom))
    @test occursin("(42)", showtest(custom, false))
end

@testset "Downstream problem display" begin
    prob = DelegatingLinearProblem(42)
    @test endswith(repr(prob), "DelegatingLinearProblem(42)")
    @test occursin(r"^Custom linear problem: .*DelegatingLinearProblem\(42\)$", showtest(prob, false))
end

@testset "PDE problem representation" begin
    prob = PDEProblem(:heat, nothing, nothing)
    @test Core.eval(@__MODULE__, Meta.parse(repr(prob))) === prob
end
