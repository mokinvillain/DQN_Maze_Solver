#pragma once
#include <vector>
#include <deque>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <numeric>

struct Transition
{
    std::vector<double> state;      
    int                 action;      
    double              reward;      
    std::vector<double> next_state; 
    bool                done;        
};

class ReplayBuffer
{
public:
    explicit ReplayBuffer(int capacity)
        : capacity_(capacity), rng_(std::random_device{}()) {}

    void push(const Transition& t)
    {
        if (static_cast<int>(buffer_.size()) >= capacity_)
            buffer_.pop_front();
        buffer_.push_back(t);
    }

    std::vector<Transition> sample(int batch_size)
    {
        if (static_cast<int>(buffer_.size()) < batch_size)
            throw std::runtime_error("[ReplayBuffer]");

        std::vector<Transition> batch;
        batch.reserve(batch_size);
        std::uniform_int_distribution<int> dist(0, static_cast<int>(buffer_.size()) - 1);
        for (int i = 0; i < batch_size; ++i)
            batch.push_back(buffer_[dist(rng_)]);
        return batch;
    }

    int  size()     const { return static_cast<int>(buffer_.size()); }
    bool ready(int batch_size) const { return size() >= batch_size; }

private:
    int                  capacity_;
    std::deque<Transition> buffer_;
    std::mt19937         rng_;
};
