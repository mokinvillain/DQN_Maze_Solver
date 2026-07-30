#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <vector>
#include <string>

#include "render/Shader.h"
#include "render/Model.h"
#include "render/Camera.h"
#include "maze/Maze.h"
#include "agent/Agent.h"

class Renderer {
public:
    Renderer(int width, int height, const char* title);
    ~Renderer();

    // 고양이 모델 로드 (obj/fbx/glb 등 Assimp 지원 포맷)
    bool loadCatModel(const std::string& path);

    // 매 프레임 렌더링
    void render(const Maze& maze,
                const Agent& agent,
                glm::vec2 goalPos,
                int episode, float totalReward);

    bool shouldClose() const;
    void pollEvents()  const;

    Camera camera;

private:
    GLFWwindow* window_ = nullptr;
    int width_, height_;

    Shader wallShader_;
    Shader catShader_;
    Shader goalShader_;

    Model  catModel_;

    // 벽 렌더링용 VAO/VBO (단위 큐브, 인스턴싱)
    unsigned int wallVAO_ = 0, wallVBO_ = 0;

    // 목표 큐브
    unsigned int goalVAO_ = 0, goalVBO_ = 0;

    void initWallMesh();
    void initGoalMesh();
    void drawWalls(const std::vector<Wall>& walls,
                   const glm::mat4& view, const glm::mat4& proj);
    void drawCat  (const Agent& agent,
                   const glm::mat4& view, const glm::mat4& proj);
    void drawGoal (glm::vec2 goalPos, float time,
                   const glm::mat4& view, const glm::mat4& proj);
    void drawHUD  (int episode, float totalReward);
};
