#pragma once
#include <vector>
#include <glm/glm.hpp>

// ─────────────────────────────────────────────
//  벽 하나 = 월드 좌표계의 AABB 직육면체
//  (x1,z1) ~ (x2,z2),  높이는 0 ~ wallHeight
// ─────────────────────────────────────────────
struct Wall {
    float x1, z1;
    float x2, z2;
    float height = 3.0f;
};

struct MazeCell {
    bool wallN = true;   // 북 (−Z)
    bool wallS = true;   // 남 (+Z)
    bool wallW = true;   // 서 (−X)
    bool wallE = true;   // 동 (+X)
    bool visited = false;
};

class Maze {
public:
    // cols = X축 셀 수,  rows = Z축 셀 수
    // cellSize  : 한 셀의 실제 크기(m)
    // wallThick : 벽 두께(m)
    Maze(int cols, int rows, float cellSize = 2.0f, float wallThick = 0.3f);

    void generate();   // DFS recursive backtracking

    // 생성된 벽 목록 (렌더러·충돌 공용)
    const std::vector<Wall>& getWalls() const { return walls_; }

    // 에이전트 시작 위치 (셀 중심 월드 좌표)
    glm::vec2 startPos()  const;
    // 목표 위치 (반대편 구석)
    glm::vec2 goalPos()   const;

    int   cols()     const { return cols_; }
    int   rows()     const { return rows_; }
    float cellSize() const { return cellSize_; }

    // 디버그: 콘솔 출력
    void print() const;

private:
    int   cols_, rows_;
    float cellSize_;
    float wallThick_;

    std::vector<std::vector<MazeCell>> grid_;  // grid_[row][col]
    std::vector<Wall> walls_;

    void dfsCarve(int col, int row);
    void buildWalls();           // grid_ → walls_ 변환
    glm::vec2 cellCenter(int col, int row) const;
};
