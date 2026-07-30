#pragma once
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

// 3인칭 추종 카메라
class Camera {
public:
    float fov      = 60.0f;
    float nearClip = 0.1f;
    float farClip  = 200.0f;

    // target 뒤 + 위에서 바라보는 오프셋 (로컬)
    float armLength  = 6.0f;   // 뒤로 거리
    float armHeight  = 4.0f;   // 위로 높이

    glm::mat4 getView()       const;
    glm::mat4 getProjection(float aspectRatio) const;

    // 에이전트 위치/방향으로 카메라 갱신
    void follow(glm::vec2 agentPos, float agentHeading);

    glm::vec3 position() const { return pos_; }

private:
    glm::vec3 pos_    = {0, 5, -5};
    glm::vec3 target_ = {0, 0,  0};
};
