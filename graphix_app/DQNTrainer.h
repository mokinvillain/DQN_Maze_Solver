#pragma once
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <numeric>
#include "DQNAgent.h"
#include "MazeEnv.h"

struct EpisodeStats
{
    int    episode;
    int    steps;
    double total_reward;
    double avg_loss;
    double epsilon;
    bool   reached_goal;
};

struct DQNTrainerConfig
{
    int         steps_per_frame = 1;
    int         log_every       = 10;
    bool        verbose         = true;
    std::string save_path       = "dqn_weights.bin";
    int         save_every      = 100;
};

class DQNTrainer
{
public:
    struct FrameStats
    {
        int                 episode;
        int                 step;
        double              episode_reward;
        double              epsilon;
        int                 buffer_size;
        int                 total_steps;
        double              avg_reward_100;
        std::vector<double> q_values;
    };

    DQNTrainer(MazeEnv& env, DQNAgent& agent,
               const DQNTrainerConfig& cfg = DQNTrainerConfig())
        : env_(env), agent_(agent), cfg_(cfg)
    {
        current_state_ = env_.reset();
    }

    int step_frame()
    {
        int completed = 0;
        for (int i = 0; i < cfg_.steps_per_frame; ++i)
        {
            Action action          = agent_.select_action(current_state_, true);
            auto result            = env_.step(action);
            auto& next_state       = result.next_state;
            double reward          = result.reward;
            bool done              = result.done;

            agent_.store(current_state_, action, reward, next_state, done);
            double loss = agent_.learn();
            if (loss >= 0.0) { episode_loss_sum_ += loss; ++loss_cnt_; }

            episode_reward_ += reward;
            current_state_   = next_state;

            if (done)
            {
                finalize_episode_();
                current_state_ = env_.reset();
                ++completed;
                break;
            }
        }
        return completed;
    }

    void train(int num_episodes)
    {
        for (int ep = 0; ep < num_episodes; ++ep)
        {
            auto state   = env_.reset();
            double ep_reward = 0.0;
            double loss_sum  = 0.0;
            int    loss_n    = 0;

            while (!env_.is_done())
            {
                Action action  = agent_.select_action(state);
                auto result    = env_.step(action);
                agent_.store(state, action, result.reward, result.next_state, result.done);
                double loss    = agent_.learn();
                if (loss >= 0.0) { loss_sum += loss; ++loss_n; }
                ep_reward     += result.reward;
                state          = result.next_state;
            }

            agent_.on_episode_end();
            reward_history_.push_back(ep_reward);
            if ((ep + 1) % cfg_.save_every == 0) {
                agent_.save(cfg_.save_path);
            }
        }
        agent_.save(cfg_.save_path);
    }

    FrameStats current_stats() const
    {
        double avg100 = 0.0;
        int n = std::min(100, static_cast<int>(reward_history_.size()));
        if (n > 0)
        {
            auto begin = reward_history_.end() - n;
            avg100 = std::accumulate(begin, reward_history_.end(), 0.0) / n;
        }
        return {
            agent_.episode_count(),
            env_.step_cnt(),
            episode_reward_,
            agent_.epsilon(),
            agent_.buffer_size(),
            agent_.total_steps(),
            avg100,
            agent_.get_q_values(current_state_)
        };
    }

    int       steps_per_frame() const { return cfg_.steps_per_frame; }
    MazeEnv&  env()             { return env_; }
    DQNAgent& agent()           { return agent_; }

private:
    MazeEnv&          env_;
    DQNAgent&         agent_;
    DQNTrainerConfig  cfg_;

    std::vector<double> current_state_;
    double episode_reward_   = 0.0;
    double episode_loss_sum_ = 0.0;
    int    loss_cnt_         = 0;
    std::vector<double> reward_history_;

    void finalize_episode_()
    {
        agent_.on_episode_end();
        reward_history_.push_back(episode_reward_);

        bool reached = (episode_reward_ > 50.0);
        int  ep      = agent_.episode_count();

        if (cfg_.verbose && ep % cfg_.log_every == 0)
            print_log_(ep, env_.step_cnt(), episode_reward_,
                       loss_cnt_ > 0 ? episode_loss_sum_ / loss_cnt_ : 0.0,
                       agent_.epsilon(), reached);

        if (ep % cfg_.save_every == 0)
            agent_.save(cfg_.save_path);

        episode_reward_   = 0.0;
        episode_loss_sum_ = 0.0;
        loss_cnt_         = 0;
    }

    static void print_log_(int ep, int steps, double reward,
                           double loss, double eps, bool reached)
    {
        std::cout
            << "Ep " << std::setw(5) << ep
            << " | steps="  << std::setw(4)  << steps
            << " | reward=" << std::setw(8)  << std::fixed << std::setprecision(2) << reward
            << " | loss="   << std::setw(8)  << std::setprecision(4) << loss
            << " | eps="    << std::setw(5)  << std::setprecision(3) << eps
            << (reached ? "  [GOAL!]" : "")
            << "\n";
    }
};
