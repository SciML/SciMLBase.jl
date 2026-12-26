using CommonSolve: step!
using Test, SciMLBase
import SymbolicIndexingInterface

struct DummySolution
    retcode::SciMLBase.ReturnCode.T
end

SciMLBase.solution_new_retcode(::DummySolution, code) = DummySolution(code)

mutable struct MutableDummySolution
    const retcode::SciMLBase.ReturnCode.T
end

SciMLBase.solution_new_retcode(::MutableDummySolution, code) = MutableDummySolution(code)

mutable struct DummyIntegrator{Alg, IIP, U, T, S} <: SciMLBase.DEIntegrator{Alg, IIP, U, T}
    uprev::U
    tprev::T
    u::U
    t::T
    dt::T
    tdir::Any
    tstops::Any
    sol::S
    discontinuity::Bool
    check_code::SciMLBase.ReturnCode.T
    postamble_calls::Int

    function DummyIntegrator(sol = DummySolution(ReturnCode.Default))
        return new{Bool, Bool, Vector{Float64}, Float64, typeof(sol)}(
            [0.0], 0, [0.0], 0, 1, 1, [],
            sol, false, ReturnCode.Success, 0
        )
    end
end

function SciMLBase.add_tstop!(integrator::DummyIntegrator, t)
    integrator.tdir * (t - integrator.t) < 0 &&
        error("Tried to add a tstop that is behind the current time. This is strictly forbidden")
    return push!(integrator.tstops, t)
end

function SciMLBase.step!(integrator::DummyIntegrator)
    t_next = integrator.t + integrator.dt
    if !isempty(integrator.tstops) && integrator.tstops[1] < t_next
        t_next = integrator.tstops[1]
    end
    integrator.uprev .= integrator.u
    integrator.u[1] += 2 * (t_next - integrator.t)
    integrator.tprev = integrator.t
    return integrator.t = t_next
end

function step_dt!(integrator, args...)
    t = integrator.t
    step!(integrator, args...)
    return integrator.t - t
end

function SciMLBase.done(integrator::DummyIntegrator)
    return integrator.t > 10
end

function SciMLBase.set_t!(integrator::DummyIntegrator, t)
    integrator.t = t
    return nothing
end

function SciMLBase.set_u!(integrator::DummyIntegrator, u)
    integrator.u .= u
    return nothing
end

function SciMLBase.derivative_discontinuity!(integrator::DummyIntegrator, discontinuity)
    integrator.discontinuity = discontinuity
    return nothing
end

SciMLBase.check_error(integrator::DummyIntegrator) = integrator.check_code
function SciMLBase.postamble!(integrator::DummyIntegrator)
    integrator.postamble_calls += 1
    return nothing
end

integrator = DummyIntegrator()
@test step_dt!(integrator, 1.5) == 2
@test step_dt!(integrator, 1.5, true) == 1.5
@test_throws ErrorException step!(integrator, -1)

SciMLBase.set_ut!(integrator, [3.0], 2.0)
@test integrator.u == [3.0]
@test integrator.t == 2.0

integrator.discontinuity = false
SymbolicIndexingInterface.finalize_parameters_hook!(integrator, :p)
@test integrator.discontinuity

@test integrator.sol.retcode == ReturnCode.Default
@test check_error(integrator) == ReturnCode.Success
@test integrator.sol.retcode == ReturnCode.Default
@test SciMLBase.check_error!(integrator) == ReturnCode.Success
@test integrator.sol.retcode == ReturnCode.Success

integrator.check_code = ReturnCode.ConvergenceFailure
@test SciMLBase.check_error!(integrator) == ReturnCode.ConvergenceFailure
@test integrator.postamble_calls == 1

let
    integrator = DummyIntegrator()
    @test 0 == @allocated SciMLBase.check_error!(integrator)
end

@testset "Retain the mutable solution when the return code is unchanged" begin
    sol = MutableDummySolution(ReturnCode.Success)
    integrator = DummyIntegrator(sol)
    @test SciMLBase.check_error!(integrator) === ReturnCode.Success
    @test integrator.sol === sol
    @test 0 == @allocated SciMLBase.check_error!(integrator)

    integrator.check_code = ReturnCode.ConvergenceFailure
    @test SciMLBase.check_error!(integrator) === ReturnCode.ConvergenceFailure
    @test integrator.sol.retcode === ReturnCode.ConvergenceFailure
    @test integrator.postamble_calls == 1
end
