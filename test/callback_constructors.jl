using SciMLBase
using Test

@testset "CallbackSet collection storage" begin
    condition(u, t, integrator) = true
    affect!(integrator) = nothing
    callback = DiscreteCallback(condition, affect!)

    callback_set = CallbackSet(Any[], Any[callback])
    @test callback_set.continuous_callbacks isa Vector{Any}
    @test callback_set.discrete_callbacks isa Vector{Any}
    @test only(callback_set.discrete_callbacks) === callback
end

@testset "VectorContinuousCallback 3-arg kwarg constructor" begin
    cond(out, u, t, integ) = (out[1] = u[1])
    aff!(integ, idx) = nothing

    cb = VectorContinuousCallback(cond, aff!, 1; abstol = 1.0e-12)
    @test cb.abstol == 1.0e-12
    @test cb.maybe_discontinuity == true

    cb_kw = VectorContinuousCallback(
        cond, aff!, 2;
        save_positions = (true, false),
        rootfind = SciMLBase.LeftRootFind,
        abstol = 1.0e-9, reltol = 0.0,
        saved_clock_partitions = (),
        maybe_discontinuity = false,
        initialize_save_discretes = false
    )
    @test cb_kw.save_positions == BitVector([true, false])
    @test cb_kw.abstol == 1.0e-9
    @test cb_kw.maybe_discontinuity == false
    @test cb_kw.initialize_save_discretes == false
    @test cb_kw.saved_clock_partitions == ()
end

# `VectorContinuousCallback` should not accept `affect_neg!`. The
# 4-arg positional form was a leftover from the v6 `ContinuousCallback`
# API that was supposed to be removed in the v7 update; downstream
# code that passed `affect_neg!` had it silently ignored, so the
# constructor itself is now removed (and so is the kwarg).
@testset "VectorContinuousCallback rejects affect_neg!" begin
    cond(out, u, t, integ) = (out[1] = u[1])
    aff!(integ, idx) = nothing
    aff_neg!(integ, idx) = nothing

    @test_throws MethodError VectorContinuousCallback(cond, aff!, aff_neg!, 1)
    @test_throws MethodError VectorContinuousCallback(
        cond, aff!, 1; affect_neg! = aff_neg!
    )
end

@testset "sign_at_zero keyword and positional compatibility" begin
    cond(u, t, integ) = u[1]
    aff!(integ) = nothing
    hook(u, t, integ) = 1
    vcond(out, u, t, integ) = (out[1] = u[1])
    vaff!(integ, events) = nothing
    vhook(u, t, integ, idx) = -1

    # Default: no hook
    @test ContinuousCallback(cond, aff!).sign_at_zero === nothing
    @test ContinuousCallback(cond, aff!, nothing).sign_at_zero === nothing
    @test VectorContinuousCallback(vcond, vaff!, 1).sign_at_zero === nothing

    # Keyword on all keyword constructors
    @test ContinuousCallback(cond, aff!; sign_at_zero = hook).sign_at_zero === hook
    @test ContinuousCallback(cond, aff!, nothing; sign_at_zero = hook).sign_at_zero === hook
    @test VectorContinuousCallback(vcond, vaff!, 1; sign_at_zero = vhook).sign_at_zero === vhook

    # The 13-argument positional form that downstream packages use still works
    cb = ContinuousCallback(
        cond, aff!, aff!, SciMLBase.INITIALIZE_DEFAULT, SciMLBase.FINALIZE_DEFAULT,
        nothing, SciMLBase.LeftRootFind, 10, (true, true), 1, 1.0e-12, 0, 1 // 100
    )
    @test cb.sign_at_zero === nothing

    # Rebuilding from all fields in order (what Accessors/ConstructionBase do) keeps the hook
    cb = ContinuousCallback(cond, aff!; sign_at_zero = hook)
    rebuilt = ContinuousCallback((getfield(cb, f) for f in fieldnames(typeof(cb)))...)
    @test rebuilt.sign_at_zero === hook
    @test typeof(rebuilt) == typeof(cb)
    vcb = VectorContinuousCallback(vcond, vaff!, 1; sign_at_zero = vhook)
    vrebuilt = VectorContinuousCallback((getfield(vcb, f) for f in fieldnames(typeof(vcb)))...)
    @test vrebuilt.sign_at_zero === vhook
    @test typeof(vrebuilt) == typeof(vcb)
end
