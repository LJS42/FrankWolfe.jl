

## interface functions for LMOs that are supported by the decomposition-invariant algorithm

"""
    is_decomposition_invariant_oracle(lmo)

Function to indicate whether the given LMO supports the decomposition-invariant interface.
This interface includes `compute_extreme_point` with a `lazy` keyword, `compute_inface_extreme_point`
and `dicg_maximum_step`.
"""
is_decomposition_invariant_oracle(::LinearMinimizationOracle) = false

"""
    compute_inface_extreme_point(lmo, direction, x; lazy, kwargs...)

LMO-like operation which computes a vertex minimizing in `direction` on the face defined by the current fixings.
Fixings are maintained by the oracle (or deduced from `x` itself).
"""
compute_inface_extreme_point(lmo, direction, x; lazy, kwargs...)

"""
    dicg_maximum_step(lmo, direction, x)

Given `x` the current iterate and `direction` the negative of the direction towards which the iterate will move,
determine a maximum step size `gamma_max`, such that `x - gamma_max * direction` is in the polytope.
The direction must preserve any affine equality constraints. The bound can
exceed one and reflects the oracle's numerical boundary checks. A zero direction
returns `Inf` because every finite step leaves the iterate unchanged.
"""
function dicg_maximum_step end

# Keep the original line-search caps in DICG and BDICG for the built-in
# oracles that previously imposed them.
_dicg_linesearch_bound(lmo, direction, x) = dicg_maximum_step(lmo, direction, x)

function _dicg_linesearch_bound(
    lmo::Union{BirkhoffPolytopeLMO,ZeroOneHypercubeLMO,UnitSimplexLMO,
               ProbabilitySimplexLMO,UnitHyperSimplexLMO,HyperSimplexLMO},
    direction,
    x,
)
    bound = dicg_maximum_step(lmo, direction, x)
    return min(one(bound), bound)
end

function _dicg_linesearch_bound(lmo::MathOptLMO, direction, x)
    bound = dicg_maximum_step(lmo, direction, x)
    return bound == Inf ? one(bound) : bound
end

"""
    decomposition_invariant_conditional_gradient(f, grad!, lmo, x0; kwargs...)

Implements the Decomposition-Invariant Conditional Gradient from:
Garber, Meshi (2016), Linear-memory and decomposition-invariant linearly convergent conditional gradient algorithm for structured polytopes.
The algorithm performs pairwise steps with the away direction computed by calls to a modified linear oracle, see [`FrankWolfe.is_decomposition_invariant_oracle`](@ref) for the extended linear minimization oracle interface required.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN
"""
function decomposition_invariant_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    lazy=false,
    use_strong_lazy=false,
    linesearch_workspace=nothing,
    sparsity_control=2.0,
    extra_vertex_storage=nothing,
    x_container=nothing,
    d_container=nothing,
)

    if !is_decomposition_invariant_oracle(lmo)
        error(
            "The provided LMO of type $(typeof(lmo)) does not support the decomposition-invariant interface",
        )
    end
    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e\n"
    headers = ("Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec")
    function format_state(state, args...)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
        )
        return rep
    end

    sparsity_control < 1 && throw(ArgumentError("sparsity_control cannot be smaller than one"))

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    x = x0

    # we don't want to overwrite x0
    if memory_mode isa InplaceEmphasis
        if x_container !== nothing
            x = x_container
            copyto!(x, x0)
        else
            # if integer, convert element type to most appropriate float
            if eltype(x) <: Integer
                x = copyto!(similar(x, float(eltype(x))), x)
            else
                x = copyto!(similar(x), x)
            end
        end
    end

    t = 0
    primal = convert(float(eltype(x)), Inf)
    step_type = ST_REGULAR
    time_start = time_ns()

    d = d_container !== nothing ? d_container : similar(x)

    if gradient === nothing
        gradient = collect(x)
    end

    if verbose
        println("\nDecomposition-Invariant Conditional Gradient Algorithm.")
        NumType = eltype(x0)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println("GRADIENstep_typeYPE: $grad_type LAZY: $lazy sparsity_control: $sparsity_control")
        println("LMO: $(typeof(lmo))")
    end

    grad!(gradient, x)
    v = x0
    phi_value = primal
    gamma = one(phi_value)
    execution_status = STATUS_RUNNING

    if lazy
        if extra_vertex_storage === nothing
            v = compute_extreme_point(lmo, gradient, lazy=lazy)
            pre_computed_set = [v]
        else
            pre_computed_set = extra_vertex_storage
        end
    end

    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end

    while t <= max_iteration && phi_value >= max(epsilon, eps(epsilon))

        # managing time limit
        time_at_loop = time_ns()
        if t == 0
            time_start = time_at_loop
        end
        # time is measured at beginning of loop for consistency throughout all algorithms
        tot_time = (time_at_loop - time_start) / 1e9

        if timeout < Inf
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                execution_status = STATUS_TIMEOUT
                break
            end
        end

        #####################
        t += 1

        # compute current iterate from active set
        primal = f(x)
        if t > 1
            grad!(gradient, x)
        end

        if lazy
            d, v, v_index, a, away_index, phi_value, step_type = lazy_standard_dicg_step(
                x,
                gradient,
                lmo,
                pre_computed_set,
                phi_value,
                epsilon,
                d;
                strong_lazification=use_strong_lazy,
                sparsity_control=sparsity_control,
            )
        else # non-lazy, call the simple and modified
            v = compute_extreme_point(lmo, gradient, lazy=lazy)
            dual_gap = dot(gradient, x) - dot(gradient, v)
            phi_value = dual_gap
            a = compute_inface_extreme_point(lmo, NegatingArray(gradient), x; lazy=lazy)
            d = muladd_memory_mode(memory_mode, d, a, v)
            # if x is epsilon-optimal, no step is taken
            step_type = phi_value < max(epsilon, eps(epsilon)) ? ST_DUALSTEP : ST_PAIRWISE
        end

        if step_type == ST_DUALSTEP
            gamma = zero(gamma)
        else
            gamma_max = _dicg_linesearch_bound(lmo, d, x)
            gamma = perform_line_search(
                line_search,
                t,
                f,
                grad!,
                gradient,
                x,
                d,
                gamma_max,
                linesearch_workspace,
                memory_mode,
            )
        end

        if lazy
            idx = findfirst(x -> x == v, pre_computed_set)
            if idx !== nothing
                push!(pre_computed_set, v)
            end
        end

        if callback !== nothing
            state = CallbackState(
                t,
                primal,
                primal - phi_value,
                phi_value,
                tot_time,
                x,
                v,
                step_type == ST_DUALSTEP ? nothing : d,
                gamma,
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            if callback(state, a, v) === false
                execution_status = STATUS_INTERRUPTED
                break
            end
        end
        if step_type != ST_DUALSTEP
            x = muladd_memory_mode(memory_mode, x, gamma, d)
        end
    end

    if execution_status === STATUS_RUNNING
        if phi_value <= max(epsilon, eps(epsilon))
            execution_status = STATUS_OPTIMAL
        elseif t >= max_iteration
            execution_status = STATUS_MAXITER
        end
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end

    # recompute everything once more for final verfication / do not record to trajectory though
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    # do also cleanup of active_set due to many operations on the same set

    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient)
    primal = f(x)
    dual_gap = dot(gradient, x) - dot(gradient, v)
    step_type = ST_LAST
    tot_time = (time_ns() - time_start) / 1e9
    if callback !== nothing
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            tot_time,
            x,
            v,
            nothing,
            zero(gamma),
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state, nothing, v)
    end
    return (
        x=x,
        v=v,
        primal=primal,
        dual_gap=dual_gap,
        status=execution_status,
        traj_data=traj_data,
    )
end

"""
    blended_decomposition_invariant_conditional_gradient(f, grad!, lmo, x0; kwargs...)

Implements the Blended variant of the Decomposition-Invariant Conditional Gradient.
The algorithm performs pairwise steps with the away direction computed by calls to a modified linear oracle, see [`FrankWolfe.is_decomposition_invariant_oracle`](@ref) for the extended linear minimization oracle interface required.

$COMMON_ARGS

$COMMON_KWARGS

$RETURN
"""
function blended_decomposition_invariant_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
    epsilon=1e-7,
    line_search::LineSearchMethod=Secant(tol=epsilon / 10),
    max_iteration=10000,
    print_iter=1000,
    trajectory=false,
    verbose=false,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    traj_data=[],
    timeout=Inf,
    lazy=false,
    use_strong_lazy=false,
    linesearch_workspace=nothing,
    sparsity_control=2.0,
    extra_vertex_storage=nothing,
    x_container=nothing,
    d_container=nothing,
)

    if !is_decomposition_invariant_oracle(lmo)
        error(
            "The provided LMO of type $(typeof(lmo)) does not support the decomposition-invariant interface",
        )
    end
    # format string for output of the algorithm
    format_string = "%6s %13s %14e %14e %14e %14e %14e\n"
    headers = ("Type", "Iteration", "Primal", "Dual", "Dual Gap", "Time", "It/sec")
    function format_state(state, args...)
        rep = (
            steptype_string[Symbol(state.step_type)],
            string(state.t),
            Float64(state.primal),
            Float64(state.primal - state.dual_gap),
            Float64(state.dual_gap),
            state.time,
            state.t / state.time,
        )
        return rep
    end

    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    if verbose
        callback = make_print_callback(callback, print_iter, headers, format_string, format_state)
    end

    x = x0
    if memory_mode isa InplaceEmphasis
        if x_container !== nothing
            x = x_container
            copyto!(x, x0)
        else
            # if integer, convert element type to most appropriate float
            if eltype(x) <: Integer
                x = copyto!(similar(x, float(eltype(x))), x)
            else
                x = copyto!(similar(x), x)
            end
        end
    end

    t = 0
    primal = convert(float(eltype(x)), Inf)
    step_type = ST_REGULAR
    time_start = time_ns()

    d = d_container !== nothing ? d_container : similar(x)

    if gradient === nothing
        gradient = collect(x)
    end

    if verbose
        println("\nBlended Decomposition-Invariant Conditional Gradient Algorithm.")
        NumType = eltype(x0)
        println(
            "MEMORY_MODE: $memory_mode STEPSIZE: $line_search EPSILON: $epsilon MAXITERATION: $max_iteration TYPE: $NumType",
        )
        grad_type = typeof(gradient)
        println("GRADIENstep_typeYPE: $grad_type LAZY: $lazy sparsity_control: $sparsity_control")
        println("LMO: $(typeof(lmo))")
    end

    grad!(gradient, x)
    v = x0
    phi_value = primal
    gamma = one(phi_value)
    execution_status = STATUS_RUNNING

    if lazy
        if extra_vertex_storage === nothing
            v = compute_extreme_point(lmo, gradient, lazy=lazy)
            pre_computed_set = [v]
        else
            pre_computed_set = extra_vertex_storage
        end
    end

    if linesearch_workspace === nothing
        linesearch_workspace = build_linesearch_workspace(line_search, x, gradient)
    end

    while t <= max_iteration && phi_value >= max(epsilon, eps(epsilon))

        # managing time limit
        time_at_loop = time_ns()
        if t == 0
            time_start = time_at_loop
        end
        # time is measured at beginning of loop for consistency throughout all algorithms
        tot_time = (time_at_loop - time_start) / 1e9

        if timeout < Inf
            if tot_time ≥ timeout
                if verbose
                    @info "Time limit reached"
                end
                execution_status = STATUS_TIMEOUT
                break
            end
        end

        #####################
        t += 1

        primal = f(x)
        if t > 1
            grad!(gradient, x)
        end

        if lazy
            d, v, v_index, a, away_index, phi_value, step_type = lazy_blended_dicg_step(
                x,
                gradient,
                lmo,
                pre_computed_set,
                phi_value,
                epsilon,
                d;
                strong_lazification=use_strong_lazy,
                sparsity_control=sparsity_control,
            )
        else # non-lazy, call the simple and modified
            a = compute_inface_extreme_point(lmo, NegatingArray(gradient), x; lazy=lazy)
            v_inface = compute_inface_extreme_point(lmo, gradient, x; lazy=lazy)
            v = compute_extreme_point(lmo, gradient, lazy=lazy)
            inface_gap = dot(gradient, a) - dot(gradient, v_inface)
            dual_gap = dot(gradient, x) - dot(gradient, v)
            phi_value = dual_gap
            if phi_value < max(epsilon, eps(epsilon))
                # x is epsilon-optimal, no step is taken
                step_type = ST_DUALSTEP
            elseif inface_gap >= phi_value / sparsity_control # in-face step
                step_type = ST_PAIRWISE
                d = muladd_memory_mode(memory_mode, d, a, v)
                gamma_max = _dicg_linesearch_bound(lmo, d, x)
            else # global FW step
                step_type = ST_REGULAR
                d = muladd_memory_mode(memory_mode, d, x, v)
                gamma_max = one(phi_value)
            end
        end
        if step_type == ST_DUALSTEP
            gamma = zero(gamma)
        else
            if step_type == ST_REGULAR
                gamma_max = one(phi_value)
            else
                gamma_max = _dicg_linesearch_bound(lmo, d, x)
            end
            gamma = perform_line_search(
                line_search,
                t,
                f,
                grad!,
                gradient,
                x,
                d,
                gamma_max,
                linesearch_workspace,
                memory_mode,
            )
        end
        if callback !== nothing
            state = CallbackState(
                t,
                primal,
                primal - phi_value,
                phi_value,
                tot_time,
                x,
                v,
                step_type == ST_DUALSTEP ? nothing : d,
                gamma,
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            if callback(state, a, v) === false
                execution_status = STATUS_INTERRUPTED
                break
            end
        end
        if step_type != ST_DUALSTEP
            x = muladd_memory_mode(memory_mode, x, gamma, d)
        end
    end

    if execution_status === STATUS_RUNNING
        if phi_value <= max(epsilon, eps(epsilon))
            execution_status = STATUS_OPTIMAL
        elseif t >= max_iteration
            execution_status = STATUS_MAXITER
        end
    end
    if execution_status === STATUS_RUNNING
        @warn "Status not set"
        execution_status = STATUS_OPTIMAL
    end

    # recompute everything once more for final verfication / do not record to trajectory though
    # this is important as some variants do not recompute f(x) and the dual_gap regularly but only when reporting
    # hence the final computation.
    # do also cleanup of active_set due to many operations on the same set

    grad!(gradient, x)
    v = compute_extreme_point(lmo, gradient)
    primal = f(x)
    dual_gap = dot(gradient, x) - dot(gradient, v)
    step_type = ST_LAST
    tot_time = (time_ns() - time_start) / 1e9
    if callback !== nothing
        state = CallbackState(
            t,
            primal,
            primal - dual_gap,
            dual_gap,
            tot_time,
            x,
            v,
            nothing,
            zero(gamma),
            f,
            grad!,
            lmo,
            gradient,
            step_type,
        )
        callback(state, nothing, v)
    end
    return (
        x=x,
        v=v,
        primal=primal,
        dual_gap=dual_gap,
        status=execution_status,
        traj_data=traj_data,
    )
end

"""
    SCDICGStats()

Counters for accepted SC-DICG steps and oracle calls. A supplied instance
accumulates counts across solves.
"""
Base.@kwdef mutable struct SCDICGStats
    iterations::Int = 0
    single_corrections::Int = 0
    double_corrections::Int = 0
    truncated_steps::Int = 0
    lmo_calls::Int = 0
end

function _sc2_coefficients(a, b, c, e, p, q)
    if !(isfinite(a) && isfinite(b) && isfinite(c) && isfinite(e) && isfinite(p) && isfinite(q))
        return nothing
    end
    scale1 = max(abs(a), abs(c))
    scale2 = max(abs(b), abs(e))
    if iszero(scale1) || iszero(scale2)
        return nothing
    end
    a, c = a / scale1, c / scale1
    b, e = b / scale2, e / scale2
    determinant = a * e - b * c
    if abs(determinant) <= sqrt(eps(float(one(determinant))))
        return nothing
    end
    beta1 = ((e * p - b * q) / determinant) / scale1
    beta2 = ((a * q - c * p) / determinant) / scale2
    return isfinite(beta1) && isfinite(beta2) ? (beta1, beta2) : nothing
end

function _sc_valid_curvature(curvature, u, y)
    threshold = sqrt(eps(float(one(curvature)))) * norm(u) * norm(y)
    return isfinite(curvature) && curvature > threshold
end

function _sc_diagnose(diagnostics, order, reason)
    if diagnostics !== nothing && order > 0
        diagnostics(order, reason)
    end
    return nothing
end

# Evaluate a candidate search direction without updating the current iterate.
# Compute the maximum feasible step size, perform line search, and return
# the step size, trial objective value, and flags indicating whether
# the step is truncated or invalid.
function _sc_trial_step(
    problem,
    direction,
    workspace,
    x,
    x_trial,
    gradient,
    primal,
    t;
    fw_step=false,
    order=0,
)
    (; f, grad!, lmo, line_search, memory_mode, diagnostics) = problem
    if !all(isfinite, direction) || all(iszero, direction)
        _sc_diagnose(diagnostics, order, :reject_direction)
        return (gamma=zero(eltype(x)), primal=primal, truncated=false, invalid=true)
    end
    gamma_max = fw_step ? one(eltype(x)) : dicg_maximum_step(lmo, direction, x)
    if !(isfinite(gamma_max) && gamma_max > 0)
        _sc_diagnose(diagnostics, order, :reject_feasibility)
        return (gamma=zero(gamma_max), primal=primal, truncated=false, invalid=true)
    end
    gamma = perform_line_search(
        line_search,
        t + 1,
        f,
        grad!,
        gradient,
        x,
        direction,
        gamma_max,
        workspace,
        memory_mode,
    )
    if !(isfinite(gamma) && 0 < gamma <= gamma_max)
        _sc_diagnose(diagnostics, order, :reject_line_search)
        return (gamma=gamma, primal=primal, truncated=false, invalid=true)
    end
    point = muladd_memory_mode(memory_mode, x_trial, x, gamma, direction)
    value = f(point)
    # A full FW step reaches the global vertex and clears the secant history.
    truncated = gamma ≈ gamma_max
    invalid_objective = !isfinite(value) || value > primal
    unchanged = !invalid_objective && point == x
    if diagnostics !== nothing && order > 0
        reason = if invalid_objective
            :reject_objective
        elseif unchanged
            :reject_unchanged
        elseif truncated
            :reject_truncation
        else
            :accept_sc
        end
        _sc_diagnose(diagnostics, order, reason)
    end
    return (gamma=gamma, primal=value, truncated=truncated, invalid=invalid_objective || unchanged)
end

function _sc_correction_step(
    problem,
    direction,
    base,
    workspace,
    x,
    x_trial,
    gradient,
    primal,
    t,
    order,
)
    # Compare descent per unit length so rescaling cannot affect acceptance.
    slope = dot(gradient, direction)
    if isfinite(slope) && slope > 0
        direction_norm = norm(direction)
        base_norm = norm(base)
        # A numerically unresolved correction can pass the normalized-slope
        # test while nearly cancelling the base direction. Its displacement
        # then stores roundoff as secant history, which later gets amplified.
        if !isfinite(direction_norm) ||
           !isfinite(base_norm) ||
           direction_norm <= sqrt(eps(float(one(eltype(direction))))) * base_norm
            _sc_diagnose(problem.diagnostics, order, :reject_unresolved_direction)
            return nothing
        end
        base_slope = dot(gradient, base)
        normalized = slope / direction_norm
        threshold = (base_slope / base_norm) / 2
        if !(normalized >= threshold) || (
            order == 2 && !(
                isfinite(direction_norm) &&
                isfinite(base_norm) &&
                isfinite(normalized) &&
                isfinite(threshold)
            )
        )
            _sc_diagnose(problem.diagnostics, order, :reject_descent)
            return nothing
        end
        trial =
            _sc_trial_step(problem, direction, workspace, x, x_trial, gradient, primal, t; order)
        if !trial.invalid && !trial.truncated
            return trial
        end
    else
        _sc_diagnose(problem.diagnostics, order, :reject_descent)
    end
    return nothing
end

"""
    secant_conjugate_decomposition_invariant_conditional_gradient(f, grad!, lmo, x0; memory=1, safeguard=true, kwargs...)

Run Secant-Conjugate Decomposition-Invariant Conditional Gradient (SC-DICG)
from the feasible point `x0`. The LMO must support the
[decomposition-invariant interface](@ref is_decomposition_invariant_oracle),
including `dicg_maximum_step(lmo, direction, x)`.
The oracle must handle secant-corrected directions that preserve the polytope's
affine equalities. Use a matrix iterate with `BirkhoffPolytopeLMO`.
Each iteration checks the global Frank–Wolfe gap. With `safeguard=true`, it
tries a global pairwise step and falls back to an in-face pairwise or
Frank–Wolfe step when needed.

With reliable secant history, try correcting the global pairwise direction first.
The corrected direction must retain at least half the descent slope per unit
length of the global pairwise direction. A valid, nontruncated correction
skips the base line search. A truncated step clears the secant history.
With `memory=2`, first try a direction conjugate to the two most recent
gradient differences, then fall back to the newest pair if necessary.

```text
Start at x₀ with no secant history.
Repeat:
    Compute the global FW vertex s and gap ⟨∇f(x), x - s⟩.
    Stop if the gap, time, or iteration limit is met.
    Compute the in-face away vertex a and set d = a - s.
    For each available history length, longest first:
        Form d_sc by subtracting the history displacements to enforce conjugacy.
        Try d_sc if its descent per unit length is at least half that of d.
        If valid and interior, accept it and skip to the update.
    Try the global pairwise direction d.
    If safeguarding and this step is invalid or truncated:
        Compute the in-face FW vertex w and try d = a - w.
        If invalid, or interior with ⟨∇f(x), d⟩ below the FW gap:
            Try the FW direction d = x - s with step bound 1.
    Stop if the selected step is invalid.
    Update x, then clear history on truncation or store the changes u and y
    in the iterate and gradient, respectively.

To try a direction, get its feasible step bound (use 1 for a FW trial)
and run the line search. Mark a step at the search bound as truncated.
```

Returns `(x, v, primal, dual_gap, status, traj_data)`. If the selected direction
cannot produce a valid nonzero step, returns the current iterate with
`STATUS_SUBOPTIMAL`.

$COMMON_ARGS

Use `epsilon` for the gap tolerance, `max_iteration` for the step limit, and
`timeout` for the time limit in seconds. Both modes default to `Secant()`.
The optional `linesearch_workspace` is used for base steps.
Corrections use a separate workspace. Set `trajectory=true` to record into `traj_data`.
A `callback(state, a, s)` can stop the algorithm before an update by returning
`false`. The optional `gradient` provides storage for the current gradient.
Pass `stats=FrankWolfe.SCDICGStats()` to count accepted steps and all LMO calls.
An optional `diagnostics(order, reason)` callback records the outcome of each
eligible correction order before the iteration callback. Missing history and
invalid curvature are reported when they prevent a trial.
"""
function secant_conjugate_decomposition_invariant_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
    memory::Integer=1,
    safeguard::Bool=true,
    line_search::LineSearchMethod=Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    timeout=Inf,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    trajectory=false,
    traj_data=[],
    linesearch_workspace=nothing,
    stats::Union{Nothing,SCDICGStats}=nothing,
    diagnostics=nothing,
)
    if memory != 1 && memory != 2
        throw(ArgumentError("memory must be 1 or 2"))
    end
    if !is_decomposition_invariant_oracle(lmo)
        throw(ArgumentError("The LMO must support the decomposition-invariant interface"))
    end
    if trajectory
        callback = make_trajectory_callback(callback, traj_data)
    end

    x = collect(x0)
    if eltype(x) <: Integer
        x = float.(x)
    end
    x_trial = similar(x)
    gradient = gradient === nothing ? copy(x) : gradient
    gradient_next = similar(gradient)
    grad!(gradient, x)

    # FrankWolfe line searches use x - gamma * d, so d stores the
    # negative of the search direction. u stores the actual displacement.
    d = similar(x)
    d_sc = similar(x)
    u = similar(x)
    y = similar(gradient)
    u_old = memory == 2 ? similar(u) : u
    y_old = memory == 2 ? similar(y) : y
    history = 0
    curvature = cross_new = cross_old = curvature_old = zero(promote_type(eltype(u), eltype(y)))
    valid_curvature = valid_old_curvature = false

    workspace = linesearch_workspace
    if workspace === nothing
        workspace = build_linesearch_workspace(line_search, x, gradient)
    end
    # Secant reuses its last trial step size, so keep the two histories separate.
    correction_workspace = build_linesearch_workspace(line_search, x, gradient)
    problem = (; f, grad!, lmo, line_search, memory_mode, diagnostics)
    primal = f(x)
    t = 0
    time_start = time_ns()

    local s, gap, status
    while true
        stats === nothing || (stats.lmo_calls += 1)
        s = compute_extreme_point(lmo, gradient)
        d = muladd_memory_mode(memory_mode, d, x, s)
        gap = dot(gradient, d)
        elapsed = (time_ns() - time_start) / 1e9
        status = if gap <= epsilon
            STATUS_OPTIMAL
        elseif elapsed >= timeout
            STATUS_TIMEOUT
        elseif t >= max_iteration
            STATUS_MAXITER
        else
            STATUS_RUNNING
        end
        if status !== STATUS_RUNNING
            break
        end

        stats === nothing || (stats.lmo_calls += 1)
        a = compute_inface_extreme_point(lmo, NegatingArray(gradient), x; lazy=false)
        d = muladd_memory_mode(memory_mode, d, a, s)
        mode = :global
        step = nothing
        correction = 0
        if diagnostics !== nothing
            if memory == 2
                if history < 2
                    _sc_diagnose(diagnostics, 2, :reject_no_history)
                elseif !(valid_curvature && valid_old_curvature)
                    _sc_diagnose(diagnostics, 2, :reject_curvature)
                end
            end
            if history == 0
                _sc_diagnose(diagnostics, 1, :reject_no_history)
            elseif !valid_curvature
                _sc_diagnose(diagnostics, 1, :reject_curvature)
            end
        end
        if history > 0 && valid_curvature
            p = dot(d, y)
            if history == 2 && valid_old_curvature
                q = dot(d, y_old)
                coefficients =
                    _sc2_coefficients(curvature, cross_new, cross_old, curvature_old, p, q)
                if coefficients !== nothing
                    beta1, beta2 = coefficients
                    @memory_mode(memory_mode, d_sc = d - beta1 * u - beta2 * u_old)
                    step = _sc_correction_step(
                        problem,
                        d_sc,
                        d,
                        correction_workspace,
                        x,
                        x_trial,
                        gradient,
                        primal,
                        t,
                        2,
                    )
                    if step !== nothing
                        correction = 2
                    end
                else
                    _sc_diagnose(diagnostics, 2, :reject_singular)
                end
            end
            if step === nothing
                beta = p / curvature
                @memory_mode(memory_mode, d_sc = d - beta * u)
                step = _sc_correction_step(
                    problem,
                    d_sc,
                    d,
                    correction_workspace,
                    x,
                    x_trial,
                    gradient,
                    primal,
                    t,
                    1,
                )
                if step !== nothing
                    correction = 1
                end
            end
            if step !== nothing
                d, d_sc = d_sc, d
            end
        end

        if step === nothing
            step = _sc_trial_step(problem, d, workspace, x, x_trial, gradient, primal, t)
            if safeguard && (step.truncated || step.invalid)
                stats === nothing || (stats.lmo_calls += 1)
                w = compute_inface_extreme_point(lmo, gradient, x; lazy=false)
                d = muladd_memory_mode(memory_mode, d, a, w)
                mode = :inface
                step = _sc_trial_step(problem, d, workspace, x, x_trial, gradient, primal, t)

                if step.invalid || (!step.truncated && dot(gradient, d) < gap)
                    d = muladd_memory_mode(memory_mode, d, x, s)
                    mode = :fw
                    step = _sc_trial_step(
                        problem,
                        d,
                        workspace,
                        x,
                        x_trial,
                        gradient,
                        primal,
                        t;
                        fw_step=true,
                    )
                end
            end

            if step.invalid
                status = STATUS_SUBOPTIMAL
                break
            end
        end

        t += 1
        if callback !== nothing
            step_type = mode === :fw ? ST_REGULAR : (step.truncated ? ST_DROP : ST_PAIRWISE)
            state = CallbackState(
                t,
                primal,
                primal - gap,
                gap,
                elapsed,
                x,
                s,
                d,
                step.gamma,
                f,
                grad!,
                lmo,
                gradient,
                step_type,
            )
            if callback(state, a, s) === false
                status = STATUS_INTERRUPTED
                break
            end
        end

        x_next = muladd_memory_mode(memory_mode, x_trial, x, step.gamma, d)
        grad!(gradient_next, x_next)
        if stats !== nothing
            stats.iterations += 1
            stats.single_corrections += correction == 1
            stats.double_corrections += correction == 2
            stats.truncated_steps += step.truncated
        end
        if step.truncated
            history = 0
            curvature = cross_new = cross_old = curvature_old = zero(curvature)
            valid_curvature = valid_old_curvature = false
        else
            if memory == 2 && history > 0
                u, u_old = u_old, u
                y, y_old = y_old, y
                curvature_old = curvature
                valid_old_curvature = valid_curvature
            end
            u = muladd_memory_mode(memory_mode, u, x_next, x)
            y = muladd_memory_mode(memory_mode, y, gradient_next, gradient)
            curvature = dot(u, y)
            valid_curvature = _sc_valid_curvature(curvature, u, y)
            if memory == 2 && history > 0
                cross_new = dot(y, u_old)
                cross_old = dot(y_old, u)
            end
            history = min(history + 1, memory)
        end
        old_x = x
        x = x_next
        x_trial = old_x
        copyto!(gradient, gradient_next)
        primal = step.primal
    end

    if callback !== nothing
        elapsed = (time_ns() - time_start) / 1e9
        state = CallbackState(
            t,
            primal,
            primal - gap,
            gap,
            elapsed,
            x,
            s,
            nothing,
            zero(gap),
            f,
            grad!,
            lmo,
            gradient,
            ST_LAST,
        )
        callback(state, nothing, s)
    end
    return (x=x, v=s, primal=primal, dual_gap=gap, status=status, traj_data=traj_data)
end

"""
Search for both lazified FW vertex and in-face vertex in strong version.
Otherwise, only search for the lazified FW vertex.
"""
function lazy_standard_dicg_step(
    x,
    gradient,
    lmo,
    pre_computed_set,
    phi_value,
    epsilon,
    d;
    strong_lazification=false,
    sparsity_control=2.0,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
)
    v_local, v_local_loc, val, a_local, a_local_loc, valM = pre_computed_set_argminmax(
        lmo,
        pre_computed_set,
        gradient,
        x;
        strong_lazification=strong_lazification,
    )
    step_type = ST_PAIRWISE
    away_index = nothing
    fw_index = nothing
    grad_dot_x = dot(gradient, x)
    grad_dot_a_local = valM
    grad_dot_lazy_fw_vertex = val

    if strong_lazification
        a_taken = a_local
        grad_dot_a_taken = grad_dot_a_local
        # in-face LMO is called directly
    else
        a_taken = compute_inface_extreme_point(lmo, NegatingArray(gradient), x)
        grad_dot_a_taken = dot(gradient, a_taken)
    end

    # Do lazy pairwise step
    if grad_dot_a_taken - grad_dot_lazy_fw_vertex >= phi_value &&
       grad_dot_a_taken - grad_dot_lazy_fw_vertex >= epsilon
        step_type = ST_LAZY
        v = v_local
        a = a_taken
        d = muladd_memory_mode(memory_mode, d, a, v)
        fw_index = v_local_loc
    else
        v = compute_extreme_point(lmo, gradient)
        grad_dot_v = dot(gradient, v)
        dual_gap = grad_dot_x - grad_dot_v

        if grad_dot_a_taken - grad_dot_v >= phi_value / sparsity_control &&
           grad_dot_a_taken - grad_dot_v >= epsilon
            a = a_taken
            d = muladd_memory_mode(memory_mode, d, a, v)
            step_type = strong_lazification ? ST_LAZY : ST_PAIRWISE
            away_index = strong_lazification ? a_local_loc : nothing
        elseif dual_gap >= phi_value / sparsity_control
            if strong_lazification
                a = compute_inface_extreme_point(lmo, NegatingArray(gradient), x)
            else
                a = a_taken
            end
            d = muladd_memory_mode(memory_mode, d, a, v)
            # lower our expectation
        else
            step_type = ST_DUALSTEP
            phi_value = min(dual_gap, phi_value / 2.0)
            a = a_taken
        end
    end

    return d, v, fw_index, a, away_index, phi_value, step_type
end

"""
Lazification for Blended DICG.
Search for in-face vertex and local FW vertex only in strong version.
"""
function lazy_blended_dicg_step(
    x,
    gradient,
    lmo,
    pre_computed_set,
    phi_value,
    epsilon,
    d;
    strong_lazification=false,
    sparsity_control=2.0,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
)
    v_local, v_local_loc, val, a_local, a_local_loc, valM = pre_computed_set_argminmax(
        lmo,
        pre_computed_set,
        gradient,
        x;
        strong_lazification=strong_lazification,
    )
    step_type = ST_PAIRWISE
    away_index = nothing
    fw_index = nothing
    grad_dot_x = dot(gradient, x)
    grad_dot_a_local = valM
    grad_dot_lazy_fw_vertex = val

    if strong_lazification
        a_taken = a_local
        v_taken = v_local
        grad_dot_a_taken = grad_dot_a_local
        grad_dot_v_taken = grad_dot_lazy_fw_vertex
    else
        a_taken = compute_inface_extreme_point(lmo, NegatingArray(gradient), x)
        v_taken = compute_inface_extreme_point(lmo, gradient, x)
        grad_dot_a_taken = dot(gradient, a_taken)
        grad_dot_v_taken = dot(gradient, v_taken)
    end

    # Do lazy pairwise step
    if grad_dot_a_taken - grad_dot_v_taken >= phi_value &&
       grad_dot_a_taken - grad_dot_v_taken >= epsilon
        step_type = ST_LAZY
        v = v_taken
        a = a_taken
        d = muladd_memory_mode(memory_mode, d, a, v)
        fw_index = v_local_loc
        away_index = a_local_loc
    else
        if strong_lazification
            v_inface = compute_inface_extreme_point(lmo, gradient, x)
            grad_dot_v_inface = dot(gradient, v_inface)

            if grad_dot_a_taken - grad_dot_v_inface >= phi_value &&
               grad_dot_a_taken - grad_dot_v_inface >= epsilon
                step_type = ST_LAZY
                v = v_inface
                a = a_taken
                d = muladd_memory_mode(memory_mode, d, a, v)
                away_index = a_local_loc
            end
        else
            v_inface = v_taken
            grad_dot_v_inface = grad_dot_v_taken
        end

        if step_type !== ST_LAZY
            v = compute_extreme_point(lmo, gradient)
            grad_dot_v = dot(gradient, v)
            dual_gap = grad_dot_x - grad_dot_v
            if dual_gap >= phi_value / sparsity_control

                if strong_lazification
                    a_taken = compute_inface_extreme_point(lmo, NegatingArray(gradient), x)
                    grad_dot_a_taken = dot(gradient, a_taken)
                end

                if grad_dot_a_taken - grad_dot_v_inface >=
                   grad_dot_x - grad_dot_v / sparsity_control
                    step_type = ST_PAIRWISE
                    a = a_taken
                    v = v_inface
                    d = muladd_memory_mode(memory_mode, d, a, v)
                else
                    step_type = ST_REGULAR
                    a = x
                    d = muladd_memory_mode(memory_mode, d, x, v)
                end
            else
                step_type = ST_DUALSTEP
                phi_value = min(dual_gap, phi_value / 2.0)
                a = a_taken
            end
        end
    end
    return d, v, fw_index, a, away_index, phi_value, step_type
end
