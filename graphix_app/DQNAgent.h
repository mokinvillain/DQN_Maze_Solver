#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <iostream>
#include <cassert>
#include "NN_DQN.h"
#include "ReplayBuffer.h"

enum class Action : int
{
    FORWARD    = 0,
    TURN_LEFT  = 1,
    TURN_RIGHT = 2,
    COUNT      = 3
};

struct DQNConfig
{
    int    state_dim          = 8;
    int    action_dim         = 3;
    int    hidden_dim         = 64;
    double lr                 = 1e-3;
    double gamma              = 0.99;
    int    batch_size         = 64;
    int    buffer_capacity    = 10000;
    int    learn_start        = 200;
    double eps_start          = 1.0;
    double eps_end            = 0.05;
    double eps_decay          = 0.995;
};

class DQNAgent
{

private:

    DQNConfig    cfg_;
    ReplayBuffer buffer_;

    std::mt19937                           rng_;          
    std::uniform_real_distribution<double> uniform_dist_;  
    std::uniform_int_distribution<int>     int_dist_;     

    double epsilon_;            
    int    total_steps_; 
    int    episode_count_;     

    NN_DQN       policy_net_;
    NN_DQN       target_net_;   

public:
    explicit DQNAgent(const DQNConfig& cfg = DQNConfig())
        : cfg_(cfg),
          buffer_(cfg.buffer_capacity),
          rng_(std::random_device{}()),
          uniform_dist_(0.0, 1.0),
          int_dist_(0, cfg.action_dim - 1),
          epsilon_(cfg.eps_start),
          total_steps_(0),
          episode_count_(0)
    {
        build_networks_();
    }

    Action select_action(const std::vector<double>& state, bool train = true)
    {
        if (train && uniform_dist_(rng_) < epsilon_)
            return static_cast<Action>(int_dist_(rng_) % cfg_.action_dim);

        auto q_values = policy_net_.predict(state);
        int best = static_cast<int>(
            std::max_element(q_values.begin(), q_values.end()) - q_values.begin());
        return static_cast<Action>(best);
    }

    void store(const std::vector<double>& state,
               Action action,
               double reward,
               const std::vector<double>& next_state,
               bool done)
    {
        buffer_.push({ state, static_cast<int>(action), reward, next_state, done });
    }

    double learn()
    {
        if (buffer_.size() < std::max(cfg_.learn_start, cfg_.batch_size))
            return -1.0;

        auto batch = buffer_.sample(cfg_.batch_size);
        double total_loss = 0.0;

        for (const auto& tr : batch)
        {
            auto q_current = policy_net_.predict(tr.state);
            double td_target;

            if (tr.done)
            {
                td_target = tr.reward;
            }
            else
            {
                auto q_next_policy = policy_net_.predict(tr.next_state);
                int best_next = std::max_element(q_next_policy.begin(), q_next_policy.end()) - q_next_policy.begin();
                auto q_next_target = target_net_.predict(tr.next_state);
                td_target = tr.reward + cfg_.gamma * q_next_target[best_next];
            }

            std::vector<double> q_target = q_current;
            q_target[tr.action] = td_target;

            total_loss += policy_net_.train_single_sample(tr.state, q_target, cfg_.lr);
        }

        ++total_steps_;

        if (total_steps_ % 200 == 0)
        {
            sync_target_network();
        }

        return total_loss / cfg_.batch_size;
    }

    void on_episode_end()
    {
        ++episode_count_;
        epsilon_ = std::max(cfg_.eps_end, epsilon_ * cfg_.eps_decay);
    }

    void sync_target_network()
    {
        target_net_.copyWeightsFrom(policy_net_);
    }

    std::vector<double> get_q_values(const std::vector<double>& state)
    {
        return policy_net_.predict(state);
    }

    void save(const std::string& path) { policy_net_.saveWeights(path); }
    void load(const std::string& path)
    {
        policy_net_.loadWeights(path);
        sync_target_network();
    }

    double epsilon()       const { return epsilon_; }
    int    total_steps()   const { return total_steps_; }
    int    episode_count() const { return episode_count_; }
    int    buffer_size()   const { return buffer_.size(); }
    const DQNConfig& config() const { return cfg_; }

    void build_networks_()
    {
        auto build = [&](NN_DQN& net)
            {
                net.add(makeLinear(cfg_.state_dim, cfg_.hidden_dim));
                net.add(new LeakyRelu()); // dead neuron 방지
                net.add(makeLinear(cfg_.hidden_dim, cfg_.hidden_dim));
                net.add(new LeakyRelu()); // dead neuron 방지
                net.add(makeLinear(cfg_.hidden_dim, cfg_.action_dim));
            };

        build(policy_net_);
        build(target_net_);
        sync_target_network();
    }
};
