// NN_DQN.h

#pragma once
#include <vector>
#include <memory>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <random>
#include "layer.h"
#include "losses.h"

static std::vector<std::vector<double>> heWeightInit(int rows, int cols)
{
    std::mt19937 gen(std::random_device{}());
    double std_dev = std::sqrt(2.0 / cols);
    std::normal_distribution<double> dist(0.0, std_dev);

    std::vector<std::vector<double>> w(rows, std::vector<double>(cols));
    for (auto& row : w)
        for (auto& v : row)
            v = dist(gen);
    return w;
}

inline Linear* makeLinear(int in, int out)
{
    auto* layer = new Linear(in, out);
    layer->weights = heWeightInit(out, in);
    layer->bias.assign(out, 0.0);
    return layer;
}

struct AdamState
{
    std::vector<std::vector<double>> mW, vW;
    std::vector<double>              mB, vB;
    int t = 0;
    void init(int out, int in)
    {
        mW.assign(out, std::vector<double>(in, 0.0));
        vW.assign(out, std::vector<double>(in, 0.0));
        mB.assign(out, 0.0);
        vB.assign(out, 0.0);
    }
};

class NN_DQN
{
public:
    std::vector<std::unique_ptr<Layer>> layers;

    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps_adam = 1e-8;

    std::vector<AdamState> adam_states_;
    bool adam_initialized_ = false;

    void add(Layer* layer)
    {
        layers.emplace_back(layer);
    }

    std::vector<double> predict(const std::vector<double>& input)
    {
        return forward_propagation(input);
    }

    std::vector<double> forward_propagation(const std::vector<double>& input)
    {
        std::vector<double> out = input;
        for (const auto& layer : layers)
            out = layer->forward(out);
        return out;
    }

    double train_single_sample(const std::vector<double>& state,
        const std::vector<double>& target,
        double lr)
    {
        std::vector<double> output = forward_propagation(state);

        double loss = 0.0;
        std::vector<double> loss_grad(output.size(), 0.0);
        for (size_t i = 0; i < output.size(); ++i)
        {
            double diff = output[i] - target[i];
            loss += diff * diff;
            loss_grad[i] = diff; 
        }
        loss /= output.size();

        backward_adam(loss_grad, lr);

        return loss;
    }

    void backward_adam(const std::vector<double>& error, double lr)
    {
        if (!adam_initialized_) init_adam_states_();

        std::vector<double> grad = error;
        int adam_idx = static_cast<int>(adam_states_.size()) - 1;

        for (auto it = layers.rbegin(); it != layers.rend(); ++it)
        {
            Layer* raw = it->get();
            Linear* lin = dynamic_cast<Linear*>(raw);

            if (lin)
            {
                auto& W = lin->weights;
                auto& b = lin->bias;
                auto& x = lin->input;
                int out_n = lin->output_neuron;
                int in_n = lin->input_neuron;

                AdamState& st = adam_states_[adam_idx--];
                st.t++;

                double st_t = std::min(st.t, 100000);
                double lr_t = lr * std::sqrt(1.0 - std::pow(beta2, st_t))
                    / (1.0 - std::pow(beta1, st_t));

                std::vector<double> dx(in_n, 0.0);

                for (int j = 0; j < out_n; ++j)
                {
                    for (int i = 0; i < in_n; ++i)
                    {
                        dx[i] += W[j][i] * grad[j];
                    }
                }

                const double max_grad = 1.0;
                for (int j = 0; j < out_n; ++j)
                {
                    double gb = std::max(-max_grad, std::min(max_grad, grad[j]));
                    st.mB[j] = beta1 * st.mB[j] + (1 - beta1) * gb;
                    st.vB[j] = beta2 * st.vB[j] + (1 - beta2) * gb * gb;
                    b[j] -= lr_t * st.mB[j] / (std::sqrt(st.vB[j]) + eps_adam);

                    for (int i = 0; i < in_n; ++i)
                    {
                        double gw = grad[j] * x[i];
                        gw = std::max(-max_grad, std::min(max_grad, gw));

                        st.mW[j][i] = beta1 * st.mW[j][i] + (1 - beta1) * gw;
                        st.vW[j][i] = beta2 * st.vW[j][i] + (1 - beta2) * gw * gw;
                        W[j][i] -= lr_t * st.mW[j][i] / (std::sqrt(st.vW[j][i]) + eps_adam);
                    }
                }

                grad = dx;
            }
            else
            {
                grad = raw->backward(grad, 0.0);
            }
        }
    }

    void copyWeightsFrom(const NN_DQN& src)
    {
        for (size_t i = 0; i < layers.size(); ++i)
        {
            Linear* dst_lin = dynamic_cast<Linear*>(layers[i].get());
            const Linear* src_lin = dynamic_cast<const Linear*>(src.layers[i].get());
            if (dst_lin && src_lin)
            {
                dst_lin->weights = src_lin->weights;
                dst_lin->bias = src_lin->bias;
            }
        }
    }

    void saveWeights(const std::string& path) const
    {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs.is_open()) return;
        for (const auto& layer : layers)
        {
            const Linear* lin = dynamic_cast<const Linear*>(layer.get());
            if (!lin) continue;
            for (const auto& row : lin->weights)
                for (double v : row)
                    ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
            for (double v : lin->bias)
                ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
    }

    void loadWeights(const std::string& path)
    {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) return;
        for (auto& layer : layers)
        {
            Linear* lin = dynamic_cast<Linear*>(layer.get());
            if (!lin) continue;
            for (auto& row : lin->weights)
                for (double& v : row)
                    ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
            for (auto& v : lin->bias)
                ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
        }
    }

private:
    void init_adam_states_()
    {
        adam_states_.clear();
        for (const auto& layer : layers)
        {
            const Linear* lin = dynamic_cast<const Linear*>(layer.get());
            if (lin)
            {
                AdamState st;
                st.init(lin->output_neuron, lin->input_neuron);
                adam_states_.push_back(std::move(st));
            }
        }
        adam_initialized_ = true;
    }
};