#pragma once
#include <string>
#include <GL/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>

class Shader {
public:
    unsigned int ID = 0;

    Shader() = default;
    Shader(const char* vertPath, const char* fragPath);

    void use() const { glUseProgram(ID); }

    void setBool (const std::string& name, bool  v) const;
    void setInt  (const std::string& name, int   v) const;
    void setFloat(const std::string& name, float v) const;
    void setVec3 (const std::string& name, const glm::vec3& v) const;
    void setMat4 (const std::string& name, const glm::mat4& v) const;

private:
    static std::string readFile(const char* path);
    static unsigned int compileShader(GLenum type, const std::string& src);
    static void checkErrors(unsigned int id, const std::string& stage);
};
