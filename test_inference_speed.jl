using Pun
using LogExpFunctions
using Profile

struct Interval
    l::Real
    u::Real
end

abstract type Node end
    
struct InternalNode <: Node
    left::Node
    right::Node
    interval::Interval
end

struct LeafNode <: Node
    value::Real
    interval::Interval
end

generate_segments(l, u) = @prob begin
    interval = Interval(l, u)
    is_leaf <<= bernoulli(0.7)
    node <<= @prob begin
        if is_leaf
            value <<= normal(0, 1)
            node .<<= LeafNode(value, interval)
            value .>>= node.value
            return node
        else
            frac <<= beta(2, 2)
            mid  .<<= l + (u - l) * frac
            frac .>>= (mid - l) / (u - l)

            left <<= generate_segments(l, mid)
            right <<= generate_segments(mid, u)
            mid .>>= left.interval.u

            node .<<= InternalNode(left, right, interval)
            left .>>= node.left
            right .>>= node.right
            return node
        end
    end
    is_leaf .>>= isa(node, LeafNode)
    return node
end;

# get_value_at searches a binary tree for
# the leaf node containing some value.
function get_value_at(x, node::LeafNode)
    @assert x >= node.interval.l && x <= node.interval.u
    return node.value
end

function get_value_at(x, node::InternalNode)
    @assert x >= node.interval.l && x <= node.interval.u
    if x <= node.left.interval.u
        get_value_at(x, node.left)
    else
        get_value_at(x, node.right)
    end
end

# Our full model
changepoint_model(xs) = @prob begin
    node <<= generate_segments(minimum(xs), maximum(xs))
    noise <<= gamma(0.5, 0.5)
    ys <<= mapM(x -> normal(get_value_at(x, node), noise), xs)
    return (node, noise), ys
end;

function changepoint_proposal(xs)
    proposal(y) = @prob begin
        node <<= generate_segments(minimum(xs), maximum(xs))
        noise <<= gamma(0.5, 0.5)
        return node, noise
    end
    return proposal
end

function do_inference(model, proposal, xs, ys, amount_of_computation)
    # For now we just grab the basis from a simulate call
    _, _, basis = simulate(model(xs))

    # Call importance_sampling to obtain weighted particles 
    # Each is a possible execution, with weight corresponding to the posterior 
    weighted_particles = Pun.importance_sampling(model(xs), proposal, ys, basis, amount_of_computation)

    # Then resample according to the weights
    # We use logsumexp trick for numerical stability
    particles, log_weights = getindex.(weighted_particles, 1), getindex.(weighted_particles, 2)
    weights = exp.(log_weights .- logsumexp(log_weights))
    resampler = @prob begin
        index <<= categorical(weights)
        return index
    end
    index, _, _ = simulate(resampler)
    return particles[index]
end;

function main()
    xs_dense = collect(range(-5, stop=5, length=50))
    ys_complex = [Int(floor(abs(x/3))) % 2 == 0 ? 2 : 0 for x in xs_dense] .+ randn(length(xs_dense)) * 0.1;

    # We only run with 1000 importance samples otherwise it's too slow
    for i = 1:10
        println("run", i)
        do_inference(changepoint_model, changepoint_proposal(xs_dense), xs_dense, ys_complex, 1000)
    end
end