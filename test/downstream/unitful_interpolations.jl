using OrdinaryDiffEq
import Unitful: @u_str

# w Unitful
rhsU(x, p, t) = p * x
pU = 0.5u"1/hr"
xU0 = 1.0u"g/L"
tspanU = (0.0u"hr", 5.0u"hr")
probU = ODEProblem(rhsU, xU0, tspanU, pU)
solU = solve(probU, Tsit5())
tU = range(tspanU[1], tspanU[2], length = 20)
xU = solU(tU)

using SciMLBase, Test
import SymbolicIndexingInterface: SymbolCache

@testset "Derivatives of selected states" begin
    f = ODEFunction((u, p, t) -> [2.0u"m/s", -3.0u"m/s"]; sys = SymbolCache([:x, :y], [], :t))
    prob = ODEProblem(f, [1.0u"m", 9.0u"m"], (0.0u"s", 1.0u"s"))
    for selection in ([1], [2, 1])
        _, ss = SciMLBase.get_save_idxs_and_saved_subsystem(prob, selection)
        states = [u[selection] for u in (prob.u0, [3.0u"m", 6.0u"m"])]
        sol = SciMLBase.build_solution(prob, nothing, collect(prob.tspan), states; saved_subsystem = ss)
        @test sol(0.5u"s", Val{1}; idxs = :x) == 2.0u"m/s"
    end
end
