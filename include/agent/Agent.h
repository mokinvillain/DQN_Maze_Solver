#pragma once
#include <vector>
#include <glm/glm.hpp>
#include "maze/Maze.h"

enum class Action {
    FORWARD     = 0,
    TURN_LEFT   = 1,
    TURN_RIGHT  = 2
};

struct AgentConfig {
    float moveSpeed  = 0.12f;   // 전진 속도 (m/step)
    float turnSpeed  = 0.08f;   // 회전 속도 (rad/step) ≈ 4.6도
    float radius     = 0.35f;   // 충돌 반지름
    int   numRays    = 5;       // 레이 수 (정면, ±45, ±90)
    float maxRayDist = 8.0f;    // 레이 최대 감지 거리
};

class Agent {
public:
    Agent(const AgentConfig& cfg = AgentConfig());

    // 환경 리셋 (새 에피소드 시작)
    void reset(glm::vec2 startPos, float startHeading = 0.0f);

    // 행동 적용 → 이동 후 벽 충돌 체크
    // 반환값: true = 이동 성공 / false = 벽 충돌
    bool applyAction(Action action, const std::vector<Wall>& walls);

    // 레이캐스트 → NN 입력용 state 벡터 반환
    // [ray0..ray4 정규화 거리, relAngle, distToGoal]  크기 = numRays + 2
    std::vector<float> getState(glm::vec2 goalPos) const;

    // Getter
    glm::vec2 pos()     const { return pos_; }
    float     heading() const { return heading_; }

private:
    AgentConfig cfg_;
    glm::vec2   pos_;
    float       heading_;   // 라디안, +X 기준 반시계

    // 단일 레이 충돌 → 정규화 거리 [0,1] 반환
    float castRay(float angleOffset, const std::vector<Wall>& walls) const;

    // 원 vs AABB 충돌 체크
    bool circleWallCollision(glm::vec2 center, float radius,
                             const Wall& wall) const;
};
