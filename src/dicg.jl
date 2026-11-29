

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
"""
dicg_maximum_step(lmo, direction, x)

"""
    decomposition_invariant_conditional_gradient(f, grad!, lmo, x0; kwargs...)

Implements the Decomposition-Invariant Conditional Gradient from:
Garber, Ofer (2016), Linear-memory and decomposition-invariant linearly convergent conditional gradient algorithm for structured polytopes.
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
    line_search::LineSearchMethod=Secant(),
    epsilon=1e-7,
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
            step_type = ST_PAIRWISE
        end

        if step_type == ST_DUALSTEP
            gamma = zero(gamma)
        else
            gamma_max = dicg_maximum_step(lmo, d, x)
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
    line_search::LineSearchMethod=Secant(),
    epsilon=1e-7,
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
            # in-face step
            if inface_gap >= phi_value / sparsity_control
                step_type = ST_PAIRWISE
                d = muladd_memory_mode(memory_mode, d, a, v)
                gamma_max = dicg_maximum_step(lmo, d, x)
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
                gamma_max = dicg_maximum_step(lmo, d, x)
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
    secant_conjugate_decomposition_invariant_conditional_gradient(f, grad!, lmo, x0; safeguard=true, kwargs...)

Run Secant-Conjugate Decomposition-Invariant Conditional Gradient (SC-DICG)
from the feasible point `x0`. The LMO
must support the [decomposition-invariant interface](@ref is_decomposition_invariant_oracle).
Each iteration checks the global Frank–Wolfe gap. With `safeguard=true`, it
tries a global pairwise step and falls back to an in-face pairwise or
Frank–Wolfe step when needed.

Both modes try the base step first. An interior pairwise step may receive a
secant correction when the curvature is reliable. The corrected step must
stay below the feasible bound and decrease the objective by at least as much
as the base step. An in-face correction must also admit a feasible step in
the reverse direction. A truncated step clears the secant history.

Returns `(x, v, primal, dual_gap, status, traj_data)`. If the selected direction
cannot produce a valid nonzero step, returns the current iterate with
`STATUS_SUBOPTIMAL`.

$COMMON_ARGS

Use `epsilon` for the gap tolerance, `max_iteration` for the step limit, and
`timeout` for the time limit in seconds. Both modes default to `Secant()`.
Pass `line_search=nothing` to bisect the directional derivative for a smooth
convex objective. The optional `linesearch_workspace` is used for base steps.
Corrections use a separate workspace. Set `trajectory=true` to record into `traj_data`.
A `callback(state, a, s)` can stop the algorithm before an update by returning
`false`. The optional `gradient` provides storage for the current gradient.
"""
function secant_conjugate_decomposition_invariant_conditional_gradient(
    f,
    grad!,
    lmo,
    x0;
    safeguard::Bool=true,
    line_search::Union{Nothing,LineSearchMethod}=Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    timeout=Inf,
    memory_mode::MemoryEmphasis=InplaceEmphasis(),
    gradient=nothing,
    callback=nothing,
    trajectory=false,
    traj_data=[],
    linesearch_workspace=nothing,
)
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
    scaled_direction = similar(x)
    u = similar(x)
    y = similar(gradient)
    has_history = false

    workspace = linesearch_workspace
    if line_search !== nothing && workspace === nothing
        workspace = build_linesearch_workspace(line_search, x, gradient)
    end
    correction_workspace =
        line_search === nothing ? nothing : build_linesearch_workspace(line_search, x, gradient)
    primal = f(x)
    t = 0
    time_start = time_ns()

    function bisect_step(direction, gamma_max)
        left, right = zero(gamma_max), gamma_max
        if dot(gradient, direction) <= 0
            return left
        end
        point = muladd_memory_mode(memory_mode, x_trial, x, right, direction)
        grad!(gradient_next, point)
        if dot(gradient_next, direction) >= 0
            return right
        end

        # The derivative along x - gamma * direction has opposite sign
        # to the dot product below. Maintain a bracket around its zero.
        for _ in 1:(precision(float(gamma_max)) + 8)
            gamma = left + (right - left) / 2
            if gamma == left || gamma == right
                break
            end
            point = muladd_memory_mode(memory_mode, x_trial, x, gamma, direction)
            grad!(gradient_next, point)
            slope = dot(gradient_next, direction)
            if iszero(slope)
                return gamma
            elseif slope > 0
                left = gamma
            else
                right = gamma
            end
        end
        return left + (right - left) / 2
    end

    feasible_bound(direction) =
        _uncapped_dicg_maximum_step(lmo, direction, x, scaled_direction, memory_mode)

    function trial_step(direction, workspace; fw_step=false)
        if !all(isfinite, direction) || all(iszero, direction)
            return (gamma=zero(eltype(x)), primal=primal, truncated=false, invalid=true)
        end
        gamma_max = fw_step ? one(eltype(x)) : feasible_bound(direction)
        if !(isfinite(gamma_max) && gamma_max > 0)
            return (gamma=zero(gamma_max), primal=primal, truncated=false, invalid=true)
        end
        gamma = if line_search === nothing
            bisect_step(direction, gamma_max)
        else
            perform_line_search(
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
        end
        if !(isfinite(gamma) && 0 < gamma <= gamma_max)
            return (gamma=gamma, primal=primal, truncated=false, invalid=true)
        end
        point = muladd_memory_mode(memory_mode, x_trial, x, gamma, direction)
        value = f(point)
        truncated = gamma ≈ gamma_max && (!fw_step || gamma ≈ feasible_bound(direction))
        return (
            gamma=gamma,
            primal=value,
            truncated=truncated,
            invalid=!isfinite(value) || value > primal || point == x,
        )
    end

    local s, gap, status
    while true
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

        a = compute_inface_extreme_point(lmo, NegatingArray(gradient), x; lazy=false)
        d = muladd_memory_mode(memory_mode, d, a, s)
        mode = :global
        step = trial_step(d, workspace)

        if safeguard && (step.truncated || step.invalid)
            w = compute_inface_extreme_point(lmo, gradient, x; lazy=false)
            d = muladd_memory_mode(memory_mode, d, a, w)
            mode = :inface
            step = trial_step(d, workspace)

            if step.invalid || (!step.truncated && dot(gradient, d) < gap)
                d = muladd_memory_mode(memory_mode, d, x, s)
                mode = :fw
                step = trial_step(d, workspace; fw_step=true)
            end
        end

        if step.invalid
            status = STATUS_SUBOPTIMAL
            break
        end

        if has_history && !step.truncated && mode !== :fw
            curvature = dot(u, y)
            # Reject a positive dot product that is too small relative to
            # the vectors that produced it.
            curvature_threshold = sqrt(eps(float(one(curvature)))) * norm(u) * norm(y)
            if isfinite(curvature) && curvature > curvature_threshold
                beta = dot(d, y) / curvature
                @memory_mode(memory_mode, d_sc = d - beta * u)
                if all(isfinite, d_sc) && dot(gradient, d_sc) > 0 &&
                   (mode !== :inface || feasible_bound(-d_sc) > 0)
                    corrected = trial_step(d_sc, correction_workspace)
                    if !corrected.invalid && !corrected.truncated && corrected.primal <= step.primal
                        d, d_sc = d_sc, d
                        step = corrected
                    end
                end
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
        has_history = !step.truncated
        if has_history
            u = muladd_memory_mode(memory_mode, u, x_next, x)
            y = muladd_memory_mode(memory_mode, y, gradient_next, gradient)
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

function _uncapped_dicg_maximum_step(
    ::Union{BirkhoffPolytopeLMO,ZeroOneHypercubeLMO},
    direction,
    x,
    scaled_direction,
    memory_mode,
)
    T = float(promote_type(eltype(x), eltype(direction)))
    bound = T(Inf)
    for idx in eachindex(x, direction)
        di = direction[idx]
        if di > 0
            bound = min(bound, x[idx] / di)
        elseif di < 0
            bound = min(bound, (one(T) - x[idx]) / -di)
        end
    end
    return max(zero(T), bound)
end

function _uncapped_dicg_maximum_step(lmo, direction, x, scaled_direction, memory_mode)
    bound = dicg_maximum_step(lmo, direction, x)
    if bound != 1 || all(iszero, direction)
        return bound
    end

    # Some DICG oracles cap the bound at one. Scale the ray until the
    # boundary is visible within that cap, then undo the scaling.
    scale = one(float(bound))
    while bound == 1
        next_scale = 2 * scale
        if !isfinite(next_scale)
            break
        end
        @memory_mode(memory_mode, scaled_direction = next_scale * direction)
        if !all(isfinite, scaled_direction)
            break
        end
        bound = dicg_maximum_step(lmo, scaled_direction, x)
        scale = next_scale
    end
    return bound * scale
end

"""
Search for both lazified FW vertex and in-face vetex in strong version.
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
