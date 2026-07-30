#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include "DQNAgent.h"

struct Wall
{
    float x_min, x_max;
    float z_min, z_max;
};

struct MazeEnvConfig
{
    float step_size           = 0.3f;
    float turn_degrees        = 90.0f;
    float ray_range           = 5.0f;
    int   ray_count           = 4;
    float reward_goal         =  100.0f;
    float reward_wall_hit     = -10.0f;
    float reward_step         = -0.1f;
    float reward_approach     =  0.5f;
    float reward_turn = -0.1f;
    bool  use_approach_reward = false;
    int   max_steps           = 200;
};

class MazeEnv
{
public:
    struct StepResult
    {
        std::vector<double> next_state;
        double reward;
        bool done;
        bool reached_goal;
    };

    MazeEnv(const std::vector<Wall>& walls,
            float goal_x, float goal_z,
            float spawn_x = 0.0f, float spawn_z = 0.0f,
            const MazeEnvConfig& cfg = MazeEnvConfig())
        : walls_(walls),
          goal_x_(goal_x), goal_z_(goal_z),
          spawn_x_(spawn_x), spawn_z_(spawn_z),
          cfg_(cfg)
    {
        reset();
    }

    std::vector<double> reset()
    {
        cat_x_     = spawn_x_;
        cat_z_     = spawn_z_;
        heading_   = 0.0f;
        step_cnt_  = 0;
        prev_dist_ = dist_to_goal();
        done_      = false;
        return get_state();
    }

    StepResult step(Action action)
    {

        float rad = heading_ * (3.14159265f / 180.0f);
        float dx = 0.0f, dz = 0.0f;
        double reward = static_cast<double>(cfg_.reward_step);

        switch (action)
        {
        case Action::FORWARD:
            dx =  std::sin(rad) * cfg_.step_size;
            dz =  std::cos(rad) * cfg_.step_size;
            break;
        case Action::TURN_LEFT:
            heading_ -= cfg_.turn_degrees;
            if (heading_ < 0.0f) heading_ += 360.0f;
            reward += static_cast<double>(cfg_.reward_turn);
            break;
        case Action::TURN_RIGHT:
            heading_ += cfg_.turn_degrees;
            if (heading_ >= 360.0f) heading_ -= 360.0f;
            reward += static_cast<double>(cfg_.reward_turn);
            break;
        default: break;
        }

        bool hit_wall = false;
        if (action == Action::FORWARD)
        {
            float nx = cat_x_ + dx;
            float nz = cat_z_ + dz;
            if (collides(nx, nz))
            {
                hit_wall = true;
                reward  += static_cast<double>(cfg_.reward_wall_hit);
            }
            else
            {
                cat_x_ = nx;
                cat_z_ = nz;
            }
        }
        float cur_dist = dist_to_goal();
        bool  reached  = (cur_dist < 0.5f);
        bool is_goal = false;
        if (reached)
        {
            reward += static_cast<double>(cfg_.reward_goal);
            done_   = true;
            is_goal = true;
        }
        else if (cfg_.use_approach_reward && action == Action::FORWARD && !hit_wall)
        {
            float improvement = prev_dist_ - cur_dist;
            if (improvement > 0.0f)
                reward += static_cast<double>(cfg_.reward_approach * improvement);
        }

        prev_dist_ = cur_dist;
        ++step_cnt_;
        if (step_cnt_ >= cfg_.max_steps) done_ = true;

        return { get_state(), reward, done_,is_goal};
    }

    std::vector<double> get_state() const
    {
        const float NORM = 20.0f;
        float gdx = goal_x_ - cat_x_;
        float gdz = goal_z_ - cat_z_;
        float gd  = std::sqrt(gdx * gdx + gdz * gdz) + 1e-6f;

        float rays[4];
        float angles[4] = {
            heading_,
            heading_ + 90.0f,
            heading_ + 180.0f,
            heading_ + 270.0f
        };
        for (int i = 0; i < 4; ++i)
        {
            float a = angles[i] * (3.14159265f / 180.0f);
            rays[i] = cast_ray(cat_x_, cat_z_, std::sin(a), std::cos(a)) / cfg_.ray_range;
            rays[i] = std::min(rays[i], 1.0f);
        }

        return {
            static_cast<double>(cat_x_ / NORM),
            static_cast<double>(cat_z_ / NORM),
            static_cast<double>(gdx / gd),
            static_cast<double>(gdz / gd),
            static_cast<double>(rays[0]),
            static_cast<double>(rays[1]),
            static_cast<double>(rays[2]),
            static_cast<double>(rays[3])
        };
    }

    float cat_x()    const { return cat_x_; }
    float cat_z()    const { return cat_z_; }
    float heading()  const { return heading_; }
    bool  is_done()  const { return done_; }
    int   step_cnt() const { return step_cnt_; }
    float goal_x()   const { return goal_x_; }
    float goal_z()   const { return goal_z_; }
    const std::vector<Wall>& walls() const { return walls_; }

    void set_walls(const std::vector<Wall>& walls) { walls_ = walls; }
    void set_goal(float x, float z) { goal_x_ = x; goal_z_ = z; }

private:
    std::vector<Wall> walls_;
    float goal_x_, goal_z_;
    float spawn_x_, spawn_z_;
    MazeEnvConfig cfg_;

    float cat_x_    = 0.0f;
    float cat_z_    = 0.0f;
    float heading_  = 0.0f;
    float prev_dist_= 0.0f;
    int   step_cnt_ = 0;
    bool  done_     = false;

    float dist_to_goal() const
    {
        float dx = goal_x_ - cat_x_;
        float dz = goal_z_ - cat_z_;
        return std::sqrt(dx * dx + dz * dz);
    }

    bool collides(float x, float z) const
    {
        const float R = 0.2f;
        for (const auto& w : walls_)
        {
            float cx = std::max(w.x_min, std::min(x, w.x_max));
            float cz = std::max(w.z_min, std::min(z, w.z_max));
            float dx = x - cx, dz = z - cz;
            if (dx * dx + dz * dz < R * R) return true;
        }
        return false;
    }

    float cast_ray(float ox, float oz, float dx, float dz) const
    {
        const int   STEPS    = 50;
        const float STEP_LEN = cfg_.ray_range / STEPS;
        for (int i = 1; i <= STEPS; ++i)
        {
            if (collides(ox + dx * STEP_LEN * i, oz + dz * STEP_LEN * i))
                return STEP_LEN * (i - 1);
        }
        return cfg_.ray_range;
    }
};
