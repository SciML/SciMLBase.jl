using Pkg

if get(ENV, "GROUP", "All") == "Reactant"
    Pkg.add(PackageSpec(name = "Reactant", version = "0.2"))
end
using SafeTestsets
using Test
using SciMLTesting

const is_APPVEYOR = (Sys.iswindows() && haskey(ENV, "APPVEYOR"))

function activate_downstream_env()
    Pkg.activate("downstream")
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    return Pkg.instantiate()
end

function activate_downstream_ad_env()
    Pkg.activate("downstream_ad")
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    return Pkg.instantiate()
end

function activate_python_env()
    Pkg.activate("python")
    Pkg.develop(PackageSpec(path = dirname(@__DIR__)))
    return Pkg.instantiate()
end

run_tests(;
    core = function ()
        @time @safetestset "Sparse CheckInit" begin
            include("sparse_checkinit.jl")
        end
        @time @safetestset "Adapt structure" begin
            include("adapt.jl")
        end
        @time @safetestset "Display" begin
            include("display.jl")
        end
        @time @safetestset "FunctionProperties extension" begin
            include("function_properties_ext.jl")
        end
        @time @safetestset "Existence functions" begin
            include("existence_functions.jl")
        end
        @time @safetestset "Public interface declarations" begin
            include("public_interface.jl")
        end
        @time @safetestset "save_discretes! without a parameter time series" begin
            include("save_discretes_without_timeseries.jl")
        end
        @time @safetestset "Compile-time trait inference" begin
            include("inference_tests.jl")
        end
        @time @safetestset "Function Building Error Messages" begin
            include("function_building_error_messages.jl")
        end
        @time @safetestset "Integrator interface" begin
            include("integrator_tests.jl")
        end
        @time @safetestset "save_discretes_if_enabled! dispatch" begin
            include("save_discretes_dispatch.jl")
        end
        @time @safetestset "Ensemble functionality" begin
            include("ensemble_tests.jl")
        end
        @time @safetestset "Ensemble RNG unit tests" begin
            include("ensemble_rng_unit.jl")
        end
        @time @safetestset "Solution interface" begin
            include("solution_interface.jl")
        end
        @time @safetestset "Public solution builder interface" begin
            include("solution_builder_interface.jl")
        end
        @time @safetestset "Interpolation types" begin
            include("interpolation_tests.jl")
        end
        @time @safetestset "PDE solutions" begin
            include("pde_solutions.jl")
        end
        @time @safetestset "DE function conversion" begin
            include("convert_tests.jl")
        end
        @time @safetestset "Function wrappers" begin
            include("function_wrappers.jl")
        end
        @time @safetestset "Split function evaluation" begin
            include("split_function_evaluation.jl")
        end
        @time @safetestset "Despecialized parameters" begin
            include("despecialized_parameters.jl")
        end
        @time @safetestset "OptimizationFunction specialization" begin
            include("optimization_function_specialization.jl")
        end
        @time @safetestset "Performance warnings" begin
            include("performance_warnings.jl")
        end
        @time @safetestset "Error hints" begin
            include("error_hint_tests.jl")
        end
        @time @safetestset "Keyword validation" begin
            include("keyword_validation.jl")
        end
        @time @safetestset "Problem building tests" begin
            include("problem_building_test.jl")
        end
        @time @safetestset "Eigenvalue problem tests" begin
            include("eigenvalue_problem_tests.jl")
        end
        @time @safetestset "ConvexOptimization problem/solution tests" begin
            include("convex_optimization_tests.jl")
        end
        @time @safetestset "HomotopyProblem tests" begin
            include("homotopy_problem_tests.jl")
        end
        @time @safetestset "Serialization tests" begin
            include("serialization_tests.jl")
        end
        @time @safetestset "Clocks" begin
            include("clock.jl")
        end
        @time @safetestset "Callback constructors" begin
            include("callback_constructors.jl")
        end
        @time @safetestset "Callback instantiation" begin
            include("callback_instantiation.jl")
        end
        @time @safetestset "NonlinearProblem Zygote cotangents" begin
            include("nonlinearproblem_zygote.jl")
        end
        @time @safetestset "Nonlinear solution autodiff" begin
            include("nonlinear_solution_ad.jl")
        end
        @time @safetestset "Enzyme inactive solver algorithms" begin
            include("enzyme_inactive_algorithm.jl")
        end
        return if !is_APPVEYOR
            @time @safetestset "Remake" begin
                include("remake_tests.jl")
            end
        end
    end,
    groups = Dict(
        "Reactant" => function ()
            @safetestset "Reactant specialization" begin
                include("reactant_specialization.jl")
            end
            return @safetestset "Reactant return codes" begin
                include("reactant_retcodes.jl")
            end
        end,
        "Downstream" => function ()
            return if !is_APPVEYOR
                activate_downstream_env()
                @time @safetestset "Ensembles of Zero Length Solutions" begin
                    include("downstream/ensemble_zero_length.jl")
                end
                @time @safetestset "Timing first batch when solving Ensembles" begin
                    include("downstream/ensemble_first_batch.jl")
                end
                @time @safetestset "solving Ensembles with multiple problems" begin
                    include("downstream/ensemble_multi_prob.jl")
                end
                @time @safetestset "Ensemble solution statistics" begin
                    include("downstream/ensemble_stats.jl")
                end
                @time @safetestset "Ensemble Optimization and Nonlinear problems" begin
                    include("downstream/ensemble_nondes.jl")
                end
                @time @safetestset "Nonlinear least squares to Optimization conversion (NLopt)" begin
                    include("downstream/nllsopt.jl")
                end
                @time @safetestset "Ensemble with DifferentialEquations automatic algorithm selection" begin
                    include("downstream/ensemble_diffeq.jl")
                end
                @time @safetestset "Ensemble RNG reproducibility" begin
                    include("downstream/ensemble_rng.jl")
                end
                @time @safetestset "Ensembles of BVProblems" begin
                    include("downstream/ensemble_bvp.jl")
                end
                @time @safetestset "Solution Indexing" begin
                    include("downstream/solution_interface.jl")
                end
                @time @safetestset "Despecialized observed getters" begin
                    include("downstream/despecialized_observed.jl")
                end
                @time @safetestset "Plots / Makie plot recipes on multi-state ODE" begin
                    include("downstream/plot_lines.jl")
                end
                @time @safetestset "Unitful interpolations" begin
                    include("downstream/unitful_interpolations.jl")
                end
                @time @safetestset "Integer idxs" begin
                    include("downstream/integer_idxs.jl")
                end
                @time @safetestset "Partial Functions" begin
                    include("downstream/partial_functions.jl")
                end
                @time @safetestset "ODE Solution Stripping" begin
                    include("downstream/ode_stripping.jl")
                end
                @time @safetestset "Tables interface with MTK" begin
                    include("downstream/tables.jl")
                end
                @time @safetestset "Initialization" begin
                    include("downstream/initialization.jl")
                end
                @time @safetestset "Table Traits" begin
                    include("downstream/traits.jl")
                end
                @time @safetestset "FunctionWrapperSpecialize remake" begin
                    include("downstream/function_wrapper_remake.jl")
                end
                @time @safetestset "SplitODEProblem cache" begin
                    include("downstream/splitodeproblem_cache.jl")
                end
                @time @safetestset "Scalar RODESolution calculate_solution_errors!" begin
                    include("downstream/rode_calculate_solution_errors.jl")
                end
            end
        end,
        "DownstreamAD" => function ()
            return if !is_APPVEYOR
                activate_downstream_ad_env()
                @time @safetestset "Autodiff Remake" begin
                    include("downstream/remake_autodiff.jl")
                end
                @time @safetestset "Autodiff Observable Functions" begin
                    include("downstream/observables_autodiff.jl")
                end
                @time @safetestset "Ensemble adjoint gradient correctness" begin
                    include("downstream/ensemble_adjoints.jl")
                end
                @time @safetestset "Enzyme through ensembles of SDEs" begin
                    include("downstream/ensemble_enzyme_sde.jl")
                end
                @time @safetestset "PDE solution adjoints" begin
                    include("downstream/pde_solution_adjoints.jl")
                end
                @time @safetestset "Symbolic solution getindex adjoints" begin
                    include("downstream/symbolic_getindex_zygote.jl")
                end
                @time @safetestset "Adjoints" begin
                    include("downstream/adjoints.jl")
                end
            end
        end,
        "SII_Remake" => function ()
            return if !is_APPVEYOR
                @time @safetestset "Remake" begin
                    include("remake_tests.jl")
                end
            end
        end,
        "SII_Downstream" => function ()
            return if !is_APPVEYOR
                activate_downstream_env()
                @time @safetestset "Symbol and integer based indexing of interpolated solutions" begin
                    include("downstream/comprehensive_indexing.jl")
                end
                @time @safetestset "Symbol and integer based indexing of integrators" begin
                    include("downstream/integrator_indexing.jl")
                end
                @time @safetestset "Problem Indexing" begin
                    include("downstream/problem_interface.jl")
                end
                @time @safetestset "ModelingToolkit Remake" begin
                    include("downstream/modelingtoolkit_remake.jl")
                end
            end
        end,
        "Python" => function ()
            return if !is_APPVEYOR
                activate_python_env()
                @time @safetestset "PythonCall" begin
                    include("python/pythoncall.jl")
                end
            end
        end,
    ),
    qa = function ()
        # QA has its own environment (test/qa/Project.toml) so that the weakdeps whose
        # extensions ExplicitImports must see can be loaded without dragging Enzyme,
        # Makie, Mooncake, ... into the Core test environment.
        activate_group_env(joinpath(@__DIR__, "qa"))
        return @time @safetestset "QA" begin
            include("qa/qa.jl")
        end
    end,
    all = ["Core"],
    umbrellas = Dict(
        # SII_Remake runs remake_tests.jl, which is already part of Core.
        "SymbolicIndexingInterface" => ["SII_Downstream"],
    ),
)
