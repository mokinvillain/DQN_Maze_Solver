#pragma once
#include <string>
#include <filesystem>

// ─────────────────────────────────────────────────────────────
//  Visual Studio 2022 에서 "작업 디렉토리"를 프로젝트 루트로
//  설정하면 아래 경로들이 그대로 동작한다.
//
//  설정 방법:
//    프로젝트 우클릭 → Properties
//    → Debugging → Working Directory
//    → $(ProjectDir)  (기본값이 이미 이것이면 OK)
// ─────────────────────────────────────────────────────────────

namespace Paths {

    // 셰이더 (확장자 .glsl, 이름 규칙: wall_vs.glsl / wall_fs.glsl)
    inline std::string shader(const std::string& name, bool isVert) {
        return "shaders/" + name + (isVert ? "_vs.glsl" : "_fs.glsl");
    }

    // 에셋 모델
    inline std::string model(const std::string& filename) {
        return "assets/models/" + filename;
    }

    // 디버그: 현재 작업 디렉토리 출력 (경로 문제 트러블슈팅용)
    inline void printWorkingDir() {
        std::cout << "[Paths] Working dir: "
                  << std::filesystem::current_path().string() << "\n";
    }
}
